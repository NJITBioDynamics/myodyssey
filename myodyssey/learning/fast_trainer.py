"""The faster training loop the paper's models were trained with (TrainConfig.fast).

It runs the algorithm of Trainer with these engineering changes:

- each world-model step, the policy step and the critic fit are captured once as CUDA graphs and then replayed,
  with fused Adam optimizers that keep their step and learning rate on the GPU;
- the replay draws of an iteration (world-model windows, then policy start states) are taken at its start;
- once the graphs exist, the updates of an iteration run on a second CUDA stream while the main stream collects the
  iteration's new steps with a copy of the policy. The updates of iteration i therefore see the replay as it was
  before iteration i's new steps (one iteration of lag), and the policy's observation normalizer receives the
  statistics of the new steps after the policy update has read it.
"""

from __future__ import annotations

import copy
from collections import Counter

import torch

from myodyssey.learning.trainer import Trainer, TrainConfig


class FastTrainer(Trainer):
    """Trainer with CUDA graphs and collection overlapped with the updates.

    Args:
        config, run_dir, device: as for Trainer.
        eager_calls: eager calls of each update before it is captured (compilation and optimizer state).
    """

    def __init__(self, config: TrainConfig, run_dir: str, device: str = "cuda:0", eager_calls: int = 3):
        super().__init__(config, run_dir, device)
        learner = self.learner
        learner.opt_wm = _capturable(learner.opt_wm)
        learner.opt_policy = _capturable(learner.opt_policy)
        learner.opt_critic = _capturable(learner.opt_critic)
        self.eager_calls = eager_calls
        self.eager_runs = Counter()
        self.graphs = {}  # name -> (graph, static inputs, static outputs)
        self.pool = torch.cuda.graph_pool_handle()  # the graphs replay one after another and share their memory
        self.side = torch.cuda.Stream()
        self.acting_policy = copy.deepcopy(self.models.policy)

    # -- optimizers ---------------------------------------------------------------------------------------------
    def set_lr(self, lr: float) -> None:
        for opt in self._optimizers().values():
            for group in opt.param_groups:
                group["lr"].fill_(lr)

    def optimizer_states(self) -> dict:
        """Portable copies (learning rate as a number, step on the host) that a plain Adam loads."""
        out = {}
        for name, opt in self._optimizers().items():
            state = opt.state_dict()
            state["state"] = {k: {key: (v.detach().to("cpu", torch.float32) if key == "step" else v)
                                  for key, v in s.items()} for k, s in state["state"].items()}
            for group in state["param_groups"]:
                group["lr"] = float(group["lr"])
                group["capturable"], group["fused"], group["foreach"] = False, None, None
            out[name] = state
        return out

    # -- graphs ---------------------------------------------------------------------------------------------------
    def _graphed(self, name: str, fn, inputs: tuple, alias: bool = False):
        """fn(*inputs): eager for the first `eager_calls` calls, then captured as a CUDA graph and replayed.

        Calls whose input shapes differ from the captured ones (a short batch of world-model windows) run eagerly.
        With `alias`, the inputs are already the static outputs of another graph and are not copied.
        """
        if name in self.graphs:
            graph, static_inputs, outputs = self.graphs[name]
            if all(x.shape == y.shape for x, y in zip(inputs, static_inputs)):
                for dst, src in zip(static_inputs, inputs):
                    if dst is not src:
                        dst.copy_(src)
                graph.replay()
                return outputs
            return fn(*inputs)
        self.eager_runs[name] += 1
        if self.eager_runs[name] <= self.eager_calls:
            return fn(*inputs)
        static_inputs = inputs if alias else tuple(x.clone() for x in inputs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            outputs = fn(*static_inputs)
        graph.replay()  # the capture only records the work
        self.graphs[name] = (graph, static_inputs, outputs)
        print(f"{name} update captured as a CUDA graph (iteration {self.iteration})", flush=True)
        return outputs

    def _updates(self, policy_phase: bool) -> tuple[dict, torch.cuda.Event]:
        """The iteration's replay draws and updates (on the current stream)."""
        learner, c = self.learner, self.config
        batches = learner.sample_wm_batches(self.replay)
        starts = self.replay.sample_states(c.learner.policy_batch) if policy_phase else None
        sampled = torch.cuda.Event()
        sampled.record()
        errors = [self._graphed("world_model", learner.wm_step, batch).clone() for batch in batches]
        errors = torch.stack(errors).mean(0)
        info = {"wm_error_first_step": errors[0].mean(), "wm_error_last_step": errors[-1].mean()}
        if policy_phase:
            starts = tuple(x for x in starts if x is not None)
            stats, obs, r, d = self._graphed("policy", learner.policy_step, starts)
            info.update({k: v.clone() for k, v in stats.items()})
            critic = self._graphed("critic", learner.critic_update, (obs, r, d), alias="policy" in self.graphs)
            info.update({k: v.clone() for k, v in critic.items()})
        return info, sampled

    # -- main loop ----------------------------------------------------------------------------------------------
    def iterate(self) -> dict:
        c = self.config
        policy_phase = self.wm_updates + 1 > c.wm_warmup_updates
        overlap = policy_phase and all(name in self.graphs for name in ("world_model", "policy", "critic"))
        if not overlap:
            self.collect(c.steps_per_iteration)
            info, _ = self._updates(policy_phase)
        else:
            policy = self.models.policy
            with torch.no_grad():
                for dst, src in zip(self.acting_policy.state_dict().values(), policy.state_dict().values()):
                    dst.copy_(src)
            main = torch.cuda.current_stream()
            self.side.wait_stream(main)
            with torch.cuda.stream(self.side):
                info, sampled = self._updates(policy_phase)
            main.wait_event(sampled)  # the draws have read the replay before the new steps overwrite it
            self.collect(c.steps_per_iteration, self.acting_policy)
            main.wait_stream(self.side)
            with torch.no_grad():
                for key in ("mean", "var", "count"):
                    getattr(policy.norm, key).copy_(getattr(self.acting_policy.norm, key))
        self.wm_updates += 1
        if policy_phase:
            self.policy_updates += 1
        return info


def _capturable(opt: torch.optim.Adam) -> torch.optim.Adam:
    """The same Adam (parameters, hyper-parameters and state) as a fused optimizer whose step and learning rate live
    on the GPU, so that a CUDA graph can capture its updates."""
    group = opt.param_groups[0]
    assert len(opt.param_groups) == 1
    device = group["params"][0].device
    new = torch.optim.Adam(group["params"], lr=torch.tensor(float(group["lr"]), device=device), betas=group["betas"],
                           eps=group["eps"], fused=True, capturable=True)
    state = opt.state_dict()
    if state["state"]:
        lr = new.param_groups[0]["lr"]
        new.load_state_dict(state)
        for g in new.param_groups:
            g["lr"], g["capturable"], g["fused"], g["foreach"] = lr, True, True, None
        for s in new.state.values():
            s["step"] = s["step"].to(device=device, dtype=torch.float32)
    return new
