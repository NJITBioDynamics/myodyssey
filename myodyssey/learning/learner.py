"""Updates of the world model, the policy (backpropagation through imagined rollouts) and the critic.

The policy maximises J = sum_h gamma^h c_h r_{h+1} + gamma^H c_H V(s_H) over H imagined steps, where the
survival weight c_{h+1} = c_h (1 - d_{h+1}) uses a smooth failure probability d, so that the whole rollout is
differentiable. d is 1 once the reference clip has ended.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from myodyssey.env.tracking_env import excitation
from myodyssey.learning.networks import Critic, Policy
from myodyssey.learning.reference_perturbation import ReferencePerturbation
from myodyssey.learning.replay import Replay
from myodyssey.learning.state import StateLayout
from myodyssey.learning.task import TrackingTask
from myodyssey.learning.world_model import WorldModel


@dataclass
class LearnerConfig:
    lr: float = 2e-4  # shared by the world model, the policy and the critic
    gamma: float = 0.99
    lam: float = 0.95  # lambda of the critic targets
    horizon: int = 32  # imagined steps per policy update
    failure_width: float = 0.02  # width (m) of the smooth termination test
    state_grad_clip: float = 10.0  # per-rollout gradient cap, in multiples of the batch median
    wm_windows: int = 2048  # windows per world-model batch
    wm_window_steps: int = 8  # autoregressive steps per window
    wm_batches: int = 8  # world-model batches per iteration
    wm_norm_count_cap: float = 2e6  # samples the world-model normalizers count at most (later ones weigh more)
    policy_batch: int = 4096  # imagined rollouts per policy update
    critic_epochs: int = 5
    critic_minibatches: int = 4


class _PerSampleGradClip(torch.autograd.Function):
    """Identity forward. Backward scales the gradient of each sample down to at most k times the batch median
    gradient norm, so that rare rollouts whose sensitivities explode through the chain do not dominate."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        norm = g.norm(dim=1, keepdim=True)
        limit = ctx.k * norm.median().clamp(min=1e-12)
        return g * (limit / norm.clamp(min=1e-12)).clamp(max=1.0), None


class Learner:
    """Optimizers and update steps.

    Args:
        world_model, task, policy, critic: the models.
        config: learning settings.
        perturbation: the reference perturbations the policy observes in part of the episodes, or None.
    """

    def __init__(self, world_model: WorldModel, task: TrackingTask, policy: Policy, critic: Critic,
                 config: LearnerConfig, perturbation: ReferencePerturbation | None = None):
        self.wm, self.task, self.policy, self.critic, self.config = world_model, task, policy, critic, config
        self.perturbation = perturbation
        self.layout = StateLayout(task.kinematics.n_independent, task.muscles.n)
        self.opt_wm = torch.optim.Adam(world_model.trainable_parameters(), lr=config.lr)
        self.opt_policy = torch.optim.Adam(policy.parameters(), lr=config.lr, betas=(0.9, 0.95))
        self.opt_critic = torch.optim.Adam(critic.parameters(), lr=config.lr)

    def set_lr(self, lr: float) -> None:
        for opt in (self.opt_wm, self.opt_policy, self.opt_critic):
            for group in opt.param_groups:
                group["lr"] = lr

    # -- world model ------------------------------------------------------------------------------------------
    def wm_loss(self, states: torch.Tensor, actions: torch.Tensor,
                clip: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """k-step autoregressive loss on windows: states [B, k + 1, D], actions [B, k + 1, A], clips [B] (terrain).

        The normalizers are updated from the first transition of each window. Returns the loss and the detached
        per-step, per-output errors [k, out_dim].
        """
        wm, task, layout = self.wm, self.task, self.layout
        k = states.shape[1] - 1
        state = layout.split(states[:, 0])
        fk = task.forward_kinematics(state)
        with torch.no_grad():
            x, heading = wm.features(state, fk, wm.muscle_torque(state, excitation(actions[:, 0]))[1])
            wm.input_norm.update(x)
            wm.output_norm.update(wm.delta(state, layout.split(states[:, 1]), heading))
            for norm in (wm.input_norm, wm.output_norm):
                norm.count.clamp_(max=self.config.wm_norm_count_cap)
        std = wm.output_norm.std
        errors = []
        for j in range(k):
            predicted, heading = wm.step(state, fk, excitation(actions[:, j]), task.terrain(state, clip))
            true = layout.split(states[:, j + 1])
            e = (wm.delta(state, predicted, heading) - wm.delta(state, true, heading)) / std
            errors.append(e.pow(2).mean(0))
            state = predicted
            if j + 1 < k:
                fk = task.forward_kinematics(state)
        per_step = torch.stack(errors)
        return per_step.mean(), per_step.detach()

    def sample_wm_batches(self, replay: Replay) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """`wm_batches` batches of windows (states, actions, first clip) from the replay."""
        c = self.config
        batches = []
        for _ in range(c.wm_batches):
            states, actions, clips = replay.gather(*replay.sample_windows(c.wm_windows, c.wm_window_steps))
            batches.append((states, actions, clips[:, 0]))
        return batches

    def wm_step(self, states: torch.Tensor, actions: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
        """One gradient step of the world model on a batch of windows; returns the per-step errors."""
        loss, per_step = self.wm_loss(states, actions, clip)
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.wm.trainable_parameters(), 1.0)
        self.opt_wm.step()
        return per_step

    def wm_update(self, replay: Replay) -> torch.Tensor:
        """`wm_batches` gradient steps on windows from the replay; returns the mean per-step errors."""
        return torch.stack([self.wm_step(*batch) for batch in self.sample_wm_batches(replay)]).mean(0)

    # -- imagination ------------------------------------------------------------------------------------------
    def imagine(self, s0, clip, t0, offset, prev_action0, perturbation_ids=None):
        """Roll the policy through the world model for `horizon` steps.

        With reference perturbation the policy observes each episode's perturbed reference and the critic the clean one.
        Returns J [B], the critic's observations [H + 1, B, O], rewards [H, B] and failure probabilities [H, B]
        (detached, for the critic) and the final survival weight [B].
        """
        task, wm, c = self.task, self.wm, self.config
        state = self.layout.split(s0)
        fk = task.forward_kinematics(state)
        survive = torch.ones(s0.shape[0], device=s0.device)
        J = torch.zeros_like(survive)
        observations, rewards, failures = [], [], []
        length = task.motions.clip_lengths_t[clip]
        prev, t = prev_action0, t0
        for h in range(c.horizon):
            obs, policy_obs = task.observations(state, fk, clip, t, offset, excitation(prev), self.perturbation,
                                                perturbation_ids)
            action = self.policy(policy_obs)
            u = excitation(action)
            rate_penalty = task.action_rate_penalty(action, prev)
            prev, prev_qd = action, state["qd"]
            state, _ = wm.step(state, fk, u, task.terrain(state, clip))
            if c.state_grad_clip > 0:
                state = self.layout.split(_PerSampleGradClip.apply(self.layout.join(state), c.state_grad_clip))
            fk = task.forward_kinematics(state)
            acceleration_penalty = task.acceleration_penalty(state["qd"], prev_qd)
            t = t + task.dt
            ref = task.reference(clip, t, offset)
            r = task.reward(fk, ref, u) + rate_penalty + acceleration_penalty
            d = task.failure_probability(fk, ref, c.failure_width)
            d = torch.where(t >= length, torch.ones_like(d), d)
            J = J + c.gamma ** h * survive * r
            survive = survive * (1 - d)
            observations.append(obs.detach())
            rewards.append(r.detach())
            failures.append(d.detach())
        obs = task.observation(state, fk, clip, t, offset, excitation(prev))
        J = J + c.gamma ** c.horizon * survive * self.critic(obs)
        observations.append(obs.detach())
        return J, torch.stack(observations), torch.stack(rewards), torch.stack(failures), survive.detach()

    def policy_update(self, replay: Replay):
        """One gradient step of the policy through imagined rollouts from replay states."""
        return self.policy_step(*replay.sample_states(self.config.policy_batch))

    def policy_step(self, s0, clip, t0, offset, prev_action0, perturbation_ids=None):
        """One gradient step of the policy through imagined rollouts from the given start states (critic and world
        model frozen). Returns statistics (device scalars) and the rollout data for the critic."""
        frozen = list(self.critic.parameters()) + self.wm.trainable_parameters()
        for p in frozen:
            p.requires_grad_(False)
        try:
            J, obs, r, d, survive = self.imagine(s0, clip, t0, offset, prev_action0, perturbation_ids)
        finally:
            for p in frozen:
                p.requires_grad_(True)
        self.opt_policy.zero_grad(set_to_none=True)
        (-J.mean()).backward()
        grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.policy.parameters(), 0.1)
        self.opt_policy.step()
        stats = {"J": J.mean().detach(), "reward": r.mean(), "survive_H": survive.mean(), "policy_grad_norm": grad_norm}
        return stats, obs, r, d

    # -- critic ---------------------------------------------------------------------------------------------------
    def critic_update(self, obs: torch.Tensor, r: torch.Tensor, d: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fit the critic to lambda-returns of the imagined rollouts: obs [H + 1, B, O], r and d [H, B]."""
        c = self.config
        H, B = r.shape
        with torch.no_grad():
            self.critic.update_norm(obs[:-1])
            V = self.critic(obs.reshape(-1, obs.shape[-1])).reshape(H + 1, B)
            returns = torch.empty_like(r)
            nxt = V[H]
            for t in reversed(range(H)):
                nxt = r[t] + c.gamma * (1 - d[t]) * ((1 - c.lam) * V[t + 1] + c.lam * nxt)
                returns[t] = nxt
        X = obs[:-1].reshape(H * B, -1)
        Y = returns.reshape(-1)
        losses = []
        for _ in range(c.critic_epochs):
            for batch in torch.randperm(X.shape[0], device=X.device).chunk(c.critic_minibatches):
                loss = (self.critic(X[batch]) - Y[batch]).pow(2).mean()
                self.opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_critic.step()
                losses.append(loss.detach())
        return {"critic_loss": torch.stack(losses).mean(), "critic_target": Y.mean()}
