"""Training loop.

Every iteration collects a few control steps of all simulated worlds with the policy plus exploration noise,
fits the world model on windows of the replay buffer, and (after a world-model warm-up) makes one policy update
through imagined rollouts and fits the critic on them.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from dataclasses import dataclass, field

import torch

from myodyssey.env.tracking_env import EnvConfig, TrackingEnv, excitation
from myodyssey.learning.auto_stop import AutoStop, AutoStopConfig
from myodyssey.learning.learner import Learner, LearnerConfig
from myodyssey.learning.models import (ModelConfig, build_models, export_policy, load_checkpoint, load_geometry,
                                       load_optimizer_state, save_checkpoint)
from myodyssey.learning.reference_perturbation import PerturbationConfig, ReferencePerturbation
from myodyssey.learning.replay import Replay
from myodyssey.learning.state import StateLayout
from myodyssey.learning.task import TaskConfig

QUIET_WORLDS_SEED_OFFSET = 7919  # the noise-free worlds are drawn from a random stream of their own


@dataclass
class TrainConfig:
    motions: str = ""  # motion file of the training clips
    spawn_activations: str = ""  # starting activations of those clips
    geometry: str = ""  # fitted muscle-path surrogate (not needed when init_checkpoint is given)
    init_checkpoint: str = ""  # start from these weights, normalizers and optimizer states
    seed: int = 0
    iterations: int = 11357  # with auto_stop: the most iterations
    lr_drop_iteration: int = 6860  # from this iteration on the lr is multiplied by lr_drop_factor (not with auto_stop)
    lr_drop_factor: float = 0.3
    steps_per_iteration: int = 2  # control steps collected per iteration
    replay_slots: int = 600  # control steps kept per world
    warmup_steps: int = 40  # control steps collected before the first update
    wm_warmup_updates: int = 300  # world-model updates before the first policy update
    action_noise: float = 0.1
    noise_free_fraction: float = 0.25  # fraction of the worlds that act without exploration noise
    policy_obs_norm_cap: float = 5e6  # samples the policy's observation normalizer counts at most
    checkpoint_every: int = 250  # policy updates
    log_every: int = 20
    compile: bool = True
    fast: bool = False  # CUDA graphs and overlapped collection (myodyssey.learning.fast_trainer): on in the paper
    perturbed_references: bool = False  # the policy observes perturbed references in part of the episodes
    env: EnvConfig = field(default_factory=EnvConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    auto_stop: AutoStopConfig = field(default_factory=AutoStopConfig)  # learning-rate drop and stop from validation


class Trainer:
    """Builds the environment and the models of a run and trains them.

    Args:
        config: training settings.
        run_dir: folder of the checkpoints, the training log and, at the end, `policy.pt` (as
            `scripts/export_policy.py` writes it: the policy of the checkpoint auto_stop chose, or else of the last
            checkpoint). A folder with checkpoints is resumed.
        device: CUDA device. The CUDA graphs of FastTrainer and the validation runs of auto_stop use the current
            device: select another GPU with CUDA_VISIBLE_DEVICES.
    """

    def __init__(self, config: TrainConfig, run_dir: str, device: str = "cuda:0"):
        self.config = c = config
        self.run_dir = run_dir
        self.device = torch.device(device)
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(c.seed)

        self.env = env = TrackingEnv(c.motions, c.spawn_activations, device, c.env,
                                     termination_distance=c.task.termination_distance, seed=c.seed)
        terrain = env.motions.is_terrain
        assert c.env.terrain_envs or terrain is None or terrain.all() or not terrain.any(), \
            "the motion file mixes flat and terrain clips: set env.terrain_envs, the worlds that play the terrain clips"
        init = load_checkpoint(c.init_checkpoint, device) if c.init_checkpoint else None
        geometry = None if init else load_geometry(c.geometry, device)
        pairs = init["world_model"]["geometry.pairs"] if init else geometry["pairs"]
        self.models = models = build_models(env.model, env.motions, env.dt, device, pairs, c.model, c.task)
        if geometry is not None:
            models.world_model.geometry.load_state_dict(geometry["state_dict"])
        self.perturbation = None
        if c.perturbed_references:
            self.perturbation = ReferencePerturbation(models.kinematics, env.motions, c.perturbation)
        self.learner = Learner(models.world_model, models.task, models.policy, models.critic, c.learner,
                               self.perturbation)
        self.layout = StateLayout(models.kinematics.n_independent, models.muscles.n)
        self.replay = Replay(c.replay_slots, env.n_envs, self.layout.dim, models.muscles.n, device,
                             perturbation_ids=self.perturbation is not None)
        self.perturbation_ids = self.perturbation.sample_ids(env.time) if self.perturbation else None
        if init:
            self._load(init, counters=False)
        # a trained policy's observation normalizer is part of the policy: it moves only once the policy is
        # updated again (an untrained one learns its statistics from the first steps on)
        self.trained_policy = init is not None
        self.iteration = self.wm_updates = self.policy_updates = 0
        self.resume()

        generator = torch.Generator().manual_seed(c.seed + QUIET_WORLDS_SEED_OFFSET)
        quiet = torch.randperm(env.n_envs, generator=generator)[:round(c.noise_free_fraction * env.n_envs)]
        self.exploration = torch.full((env.n_envs, 1), c.action_noise, device=self.device)
        self.exploration[quiet.to(self.device)] = 0.0
        self.prev_action = models.policy.initial_action.expand(env.n_envs, -1).clone()
        self.stats = {"episodes": 0, "failed": 0, "steps": 0}
        if c.compile:
            models.task.forward_kinematics = torch.compile(models.task.forward_kinematics)
            models.task.observations = torch.compile(models.task.observations)
            models.world_model.step = torch.compile(models.world_model.step)

    # -- checkpoints --------------------------------------------------------------------------------------------
    def _optimizers(self) -> dict:
        return {"world_model": self.learner.opt_wm, "policy": self.learner.opt_policy,
                "critic": self.learner.opt_critic}

    def _load(self, checkpoint: dict, counters: bool) -> None:
        models = self.models
        # strict=False only for the zero-initialized heightmap inputs a flat checkpoint does not have
        for network, name in ((models.world_model, "world_model"), (models.policy, "policy"),
                              (models.critic, "critic")):
            missing, unexpected = network.load_state_dict(checkpoint[name], strict=False)
            assert not unexpected and all(k.startswith("extra.") for k in missing), (name, missing, unexpected)
        for name, opt in self._optimizers().items():
            load_optimizer_state(opt, checkpoint["optimizers"][name])
        if counters:
            self.iteration = checkpoint["iteration"]
            self.policy_updates = checkpoint["policy_updates"]
            self.wm_updates = self.policy_updates + self.config.wm_warmup_updates

    def resume(self) -> None:
        """Continue from the newest checkpoint of the run directory, if any (the replay starts empty)."""
        folder = os.path.join(self.run_dir, "checkpoints")
        found = {int(m.group(1)): f for f in os.listdir(folder) if (m := re.fullmatch(r"model_(\d+)\.pt", f))}
        if found:
            newest = found[max(found)]
            self._load(load_checkpoint(os.path.join(folder, newest), self.device), counters=True)
            print(f"resumed from {newest} (iteration {self.iteration})")

    def optimizer_states(self) -> dict:
        return {name: opt.state_dict() for name, opt in self._optimizers().items()}

    def set_lr(self, lr: float) -> None:
        self.learner.set_lr(lr)

    def save(self) -> str:
        path = os.path.join(self.run_dir, "checkpoints", f"model_{self.iteration}.pt")
        save_checkpoint(path, self.models, self.optimizer_states(), self.iteration, self.policy_updates,
                        dataclasses.asdict(self.config))
        return path

    # -- data collection ----------------------------------------------------------------------------------------
    @torch.no_grad()
    def collect(self, n_steps: int, policy: torch.nn.Module | None = None) -> None:
        """Run `n_steps` control steps of every world with `policy` (default: the trained one) plus exploration
        noise and store them in the replay."""
        env, models, replay = self.env, self.models, self.replay
        policy = policy or models.policy
        for _ in range(n_steps):
            state = env.body_state(models.kinematics)
            fk = models.task.forward_kinematics(state)
            _, obs = models.task.observations(state, fk, env.clip, env.time, env.offset,
                                              excitation(self.prev_action), self.perturbation, self.perturbation_ids)
            if self.policy_updates or not self.trained_policy:
                policy.update_norm(obs)
                policy.norm.count.clamp_(max=self.config.policy_obs_norm_cap)
            deterministic = policy(obs)
            action = (deterministic + self.exploration * torch.randn_like(deterministic)).clamp(-1.0, 1.0)
            replay.put_state(self.layout.join(state), env.clip, env.time, env.offset, self.prev_action,
                             self.perturbation_ids)
            failed, truncated = env.step(action)
            done = failed | truncated
            replay.put_action(action, ~done)
            self.prev_action = deterministic.clone()
            self.prev_action[done] = policy.initial_action
            if self.perturbation is not None and done.any():  # new episodes: new perturbations from their start
                self.perturbation_ids[done] = self.perturbation.sample_ids(env.time[done])
            self.stats["episodes"] += int(done.sum())
            self.stats["failed"] += int(failed.sum())
            self.stats["steps"] += env.n_envs
        # the newest state, so that the last transition's successor is in the buffer
        replay.put_state(self.layout.join(env.body_state(models.kinematics)), env.clip, env.time, env.offset,
                         self.prev_action, self.perturbation_ids)

    # -- main loop ----------------------------------------------------------------------------------------------
    def iterate(self) -> dict:
        """One iteration: collect, update the world model and (after its warm-up) the policy and the critic."""
        c = self.config
        self.collect(c.steps_per_iteration)
        errors = self.learner.wm_update(self.replay)
        self.wm_updates += 1
        info = {"wm_error_first_step": errors[0].mean(), "wm_error_last_step": errors[-1].mean()}
        if self.wm_updates > c.wm_warmup_updates:
            policy_info, obs, r, d = self.learner.policy_update(self.replay)
            info.update(policy_info)
            info.update(self.learner.critic_update(obs, r, d))
            self.policy_updates += 1
        return info

    def _checkpoints(self) -> dict[int, str]:
        """{policy updates: path} of the run's checkpoints."""
        folder = os.path.join(self.run_dir, "checkpoints")
        found = (re.fullmatch(r"model_(\d+)\.pt", f) for f in os.listdir(folder))
        return {int(m.group(1)) - self.config.wm_warmup_updates: os.path.join(folder, m.group(0)) for m in found if m}

    def train(self) -> None:
        c = self.config
        auto = (AutoStop(c.auto_stop, self.run_dir, c.task.termination_distance, c.checkpoint_every)
                if c.auto_stop.enabled else None)
        if auto:
            for updates, path in self._checkpoints().items():  # a resumed run validates what it has not yet
                auto.submit(updates, path)
        self.collect(c.warmup_steps)
        rows: dict[str, list[torch.Tensor]] = {}
        start, last_saved = time.time(), self.iteration  # a resumed run starts at its newest checkpoint
        with open(os.path.join(self.run_dir, "train_log.jsonl"), "a") as log:
            while self.iteration < c.iterations:
                if self.policy_updates and self.policy_updates % c.checkpoint_every == 0 \
                        and last_saved != self.iteration:
                    path = self.save()
                    last_saved = self.iteration
                    if auto:
                        auto.submit(self.policy_updates, path)
                if auto and auto.poll(self.policy_updates) == "stop":
                    break
                dropped = auto.dropped if auto else self.iteration >= c.lr_drop_iteration
                lr = c.learner.lr * (c.lr_drop_factor if dropped else 1.0)
                self.set_lr(lr)
                for k, v in self.iterate().items():
                    rows.setdefault(k, []).append(v)
                self.iteration += 1
                if self.iteration % c.log_every == 0:
                    self._log(log, rows, lr, start)
                    rows = {}
        path = self.save()
        if auto:
            path = auto.finish(self._checkpoints())
        torch.save(export_policy(load_checkpoint(path, "cpu")), os.path.join(self.run_dir, "policy.pt"))

    def _log(self, log, rows: dict[str, list[torch.Tensor]], lr: float, start: float) -> None:
        """Write and print the means of the logged values (one transfer from the GPU per row)."""
        row = dict(zip(rows, torch.stack([torch.stack(v).mean() for v in rows.values()]).tolist()))
        row.update(iteration=self.iteration, policy_updates=self.policy_updates, lr=lr,
                   hours=(time.time() - start) / 3600, gpu_memory_gb=torch.cuda.max_memory_allocated() / 1e9,
                   **self.stats)
        if self.stats["episodes"]:
            row["failed_fraction"] = self.stats["failed"] / self.stats["episodes"]
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        self.stats = {"episodes": 0, "failed": 0, "steps": 0}
