"""Flat state vector of the body, as stored in the replay buffer and predicted by the world model."""

from __future__ import annotations

import torch

FIELDS = ("root_pos", "root_quat", "q", "root_lin_vel", "root_ang_vel", "qd", "act")


class StateLayout:
    """Slices of the state fields in one flat vector per environment.

    Fields, in order: root position (world frame), root orientation (wxyz), independent joint angles, root linear
    velocity (world frame), root angular velocity (root frame, as in the free joint's qvel[3:6]), independent joint
    velocities and muscle activations.
    """

    def __init__(self, n_independent: int, n_muscles: int):
        sizes = (3, 4, n_independent, 3, 3, n_independent, n_muscles)
        self.slices: dict[str, slice] = {}
        start = 0
        for name, size in zip(FIELDS, sizes):
            self.slices[name] = slice(start, start + size)
            start += size
        self.dim = start

    def split(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: x[:, s] for name, s in self.slices.items()}

    def join(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([state[name] for name in FIELDS], dim=1)
