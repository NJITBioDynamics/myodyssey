"""Tracking evaluation: every clip once from its first frame, without early termination.

A clip fails at threshold d if the mean distance of the tracked bodies to the reference exceeds d at any frame.
The tracking error (MPJPE) is that distance averaged over the frames before the clip's first failure at the
training threshold (all frames if it never fails).
"""

from __future__ import annotations

import re

import numpy as np
import torch

from myodyssey.env.tracking_env import EnvConfig, TrackingEnv, excitation
from myodyssey.learning.models import Models, load_checkpoint, models_from_checkpoint

THRESHOLDS = (0.5, 0.3, 0.2, 0.15)


@torch.no_grad()
def evaluate(checkpoint_path: str, motions_path: str, spawn_path: str, clips: list[str] | None = None,
             n_envs: int = 1024, device: str = "cuda:0", action_noise: float = 0.0, seed: int = 0,
             thresholds: tuple[float, ...] = THRESHOLDS) -> dict:
    """Success rates (%) at each threshold, mean MPJPE (mm) and mean excitation, with per-clip results.

    Args:
        checkpoint_path: training checkpoint or exported policy.
        motions_path, spawn_path: evaluation clips and their starting activations.
        clips: names of the clips to evaluate (default: all clips of the motion file).
        n_envs: clips simulated in parallel.
        action_noise: standard deviation of Gaussian noise added to the actions (0: deterministic policy).
        seed: seed of the action noise.
        thresholds: failure thresholds (m) to report; the training threshold is always included.
    """
    torch.set_float32_matmul_precision("high")
    checkpoint = load_checkpoint(checkpoint_path, device, policy_only=True)
    training_threshold = float(checkpoint["config"]["task"]["termination_distance"])
    thresholds = tuple(sorted(set(thresholds) | {training_threshold}, reverse=True))
    env = TrackingEnv(motions_path, spawn_path, device, EnvConfig(n_envs=n_envs, episode_seconds=1e6),
                      termination_distance=float("inf"), seed=seed)
    models = models_from_checkpoint(checkpoint, env.model, env.motions, env.dt, device)
    models.policy.eval()
    noise = torch.Generator(device=device).manual_seed(seed + 1)

    names = env.motions.clip_names
    ids = np.arange(len(names)) if clips is None else np.array([names.index(c) for c in clips])
    ids = ids[np.argsort(env.motions.clip_lengths[ids], kind="stable")]  # batches of similar length
    per_clip = []
    for start in range(0, len(ids), n_envs):
        per_clip += _run_batch(env, models, ids[start:start + n_envs], thresholds, training_threshold,
                               action_noise, noise)
    return {"summary": summarize(per_clip), "per_clip": per_clip}


def summarize(per_clip: list[dict]) -> dict:
    """Success rates (%) at each threshold of the per-clip results, their clips, hours, mean MPJPE (mm) and mean
    excitation."""
    keys = [k for k in per_clip[0] if k.startswith("success_")]
    summary = {k: 100 * float(np.mean([c[k] for c in per_clip])) for k in keys}
    summary.update(clips=len(per_clip), hours=sum(c["seconds"] for c in per_clip) / 3600,
                   mpjpe_mm=float(np.mean([c["mpjpe_mm"] for c in per_clip])),
                   excitation=float(np.mean([c["excitation"] for c in per_clip])))
    return summary


def summarize_groups(per_clip: list[dict], pattern: str) -> dict[str, dict]:
    """summarize() of each group of clips. A clip's group is the first group of the regular expression `pattern` in
    its name, "other" if the name does not match."""
    groups: dict[str, list[dict]] = {}
    for c in per_clip:
        match = re.search(pattern, c["clip"])
        groups.setdefault(match.group(1) if match else "other", []).append(c)
    return {name: summarize(groups[name]) for name in sorted(groups)}


def _run_batch(env: TrackingEnv, models: Models, batch: np.ndarray, thresholds: tuple[float, ...],
               training_threshold: float, action_noise: float, noise: torch.Generator) -> list[dict]:
    """Play the clips `batch` (one per world; spare worlds repeat clips and are not scored) to their ends."""
    n, n_scored, dev = env.n_envs, len(batch), env.device
    order = np.resize(batch, n)
    env.reset(torch.arange(n, device=dev), order, np.zeros(n, dtype=np.float32))
    env.sim.forward()
    alive = torch.zeros(n, dtype=torch.bool, device=dev)
    alive[:n_scored] = True
    ok = {th: alive.clone() for th in thresholds}
    tracked_frames, error, frames, mean_excitation = (torch.zeros(n, device=dev) for _ in range(4))
    first_failure = torch.full((n,), -1, dtype=torch.long, device=dev)
    prev = models.policy.initial_action.expand(n, -1).clone()
    for step in range(int(np.ceil(float(env.motions.clip_lengths[batch].max()) / env.dt)) + 2):
        state = env.body_state(models.kinematics)
        fk = models.task.forward_kinematics(state)
        action = models.policy(models.task.observation(state, fk, env.clip, env.time, env.offset, excitation(prev)))
        executed = action
        if action_noise > 0:
            executed = (action + action_noise * torch.randn(action.shape, device=dev, generator=noise)).clamp(-1, 1)
        failed, truncated = env.step(executed)
        prev = action
        broken = alive & failed  # without termination a world fails only when its physics blew up: the clip fails
        first_failure[broken & ok[training_threshold] & (first_failure < 0)] = step
        for th in thresholds:
            ok[th] &= ~broken
        alive &= ~(failed | truncated)
        if not alive.any():
            break
        deviation = env.deviation()
        first_failure[ok[training_threshold] & alive & (deviation > training_threshold) & (first_failure < 0)] = step
        for th in thresholds:
            ok[th] &= ~(alive & (deviation > th))
        tracking = alive & ok[training_threshold]
        tracked_frames += tracking.float()
        error += tracking.float() * deviation
        frames += alive.float()
        mean_excitation += alive.float() * env.sim.data.ctrl.clamp(0, 1).mean(-1)
    return [{
        "clip": env.motions.clip_names[order[k]],
        "seconds": float(env.motions.clip_lengths[order[k]]),
        **{f"success_{th}m": bool(ok[th][k]) for th in thresholds},
        "mpjpe_mm": 1000 * float(error[k] / tracked_frames[k].clamp(min=1)),
        "excitation": float(mean_excitation[k] / frames[k].clamp(min=1)),
        "first_failure_s": float((first_failure[k] + 1) * env.dt) if first_failure[k] >= 0 else None,
    } for k in range(n_scored)]
