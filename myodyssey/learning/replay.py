"""Ring buffer of simulator transitions on the GPU.

Slot p of environment n holds the state s_t with its reference clip, clip time and offset, the previous noise-free
policy action, the executed action a_t (with exploration noise), and `valid[p, n]`, which says whether slot p + 1
holds the successor of s_t under a_t. It is False when the environment reset during the step.
"""

from __future__ import annotations

import torch


class Replay:
    """Args: capacity (slots per environment), n_envs, state_dim, action_dim, device, and whether to store the
    reference-perturbation id of each state's episode."""

    def __init__(self, capacity: int, n_envs: int, state_dim: int, action_dim: int, device: str | torch.device,
                 perturbation_ids: bool = False):
        device = torch.device(device)
        self.capacity, self.n_envs, self.device = capacity, n_envs, device
        self.state = torch.zeros(capacity, n_envs, state_dim, device=device)
        self.action = torch.zeros(capacity, n_envs, action_dim, device=device)
        self.prev_action = torch.zeros(capacity, n_envs, action_dim, device=device)
        self.clip = torch.zeros(capacity, n_envs, dtype=torch.long, device=device)
        self.time = torch.zeros(capacity, n_envs, device=device)
        self.offset = torch.zeros(capacity, n_envs, 3, device=device)
        self.perturbation_ids = torch.zeros(capacity, n_envs, 4, device=device) if perturbation_ids else None
        self.valid = torch.zeros(capacity, n_envs, dtype=torch.bool, device=device)
        self.filled = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.ptr = 0  # slot of the newest state, which has no action yet

    def put_state(self, state, clip, time, offset, prev_action, perturbation_ids=None) -> None:
        p = self.ptr
        self.state[p], self.clip[p], self.time[p], self.offset[p] = state, clip, time, offset
        self.prev_action[p] = prev_action
        if self.perturbation_ids is not None:
            self.perturbation_ids[p] = perturbation_ids
        self.valid[p] = False
        self.filled[p] = True

    def put_action(self, action, successor_valid) -> None:
        """Action taken in the newest state; then advance to the next slot."""
        p = self.ptr
        self.action[p] = action
        self.valid[p] = successor_valid
        self.ptr = (p + 1) % self.capacity

    def sample_windows(self, batch: int, k: int, max_tries: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """Up to `batch` windows of k consecutive valid transitions: slots [B, k + 1] and environments [B]."""
        steps = torch.arange(k + 1, device=self.device)
        found_p, found_n = [], []
        need = batch
        for _ in range(max_tries):
            draws = 2 * need + 64
            p = torch.randint(self.capacity, (draws,), device=self.device)
            n = torch.randint(self.n_envs, (draws,), device=self.device)
            slots = (p[:, None] + steps) % self.capacity
            good = self.valid[slots[:, :k], n[:, None]].all(1)
            found_p.append(p[good][:need])
            found_n.append(n[good][:need])
            need -= int(found_p[-1].shape[0])
            if need <= 0:
                break
        p, n = torch.cat(found_p), torch.cat(found_n)
        assert len(p) > 0, "no valid windows"
        assert bool(self.filled[(p + k) % self.capacity].all()), "window ends in an empty slot"
        return (p[:, None] + steps) % self.capacity, n

    def gather(self, slots: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """States, actions and clips [B, k + 1, ...] of the windows from sample_windows."""
        envs = n[:, None].expand_as(slots)
        return self.state[slots, envs], self.action[slots, envs], self.clip[slots, envs]

    def sample_states(self, batch: int):
        """`batch` stored states (imagination starts): state, clip, time, offset, previous action, perturbation ids."""
        filled = self.filled.nonzero().squeeze(-1)
        p = filled[torch.randint(len(filled), (batch,), device=self.device)]
        if len(filled) > 1:  # the newest slot has no action yet; use the one before
            p = torch.where(p == self.ptr, (p - 1) % self.capacity, p)
        n = torch.randint(self.n_envs, (batch,), device=self.device)
        ids = self.perturbation_ids[p, n] if self.perturbation_ids is not None else None
        return self.state[p, n], self.clip[p, n], self.time[p, n], self.offset[p, n], self.prev_action[p, n], ids
