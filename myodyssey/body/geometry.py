"""Muscle-path surrogate: tendon lengths and moment arms as a smooth function of posture.

MuJoCo computes tendon lengths and moment arms with wrapping geometry that torch cannot differentiate through.
This network replaces it inside the world model. Both quantities depend only on the independent joints (the
dependent joints follow their coupling polynomials and the free joint changes no length), and moment arms are
kept only on the (muscle, joint) pairs that are ever non-zero. The network is fitted offline to the simulator
(scripts/fit_geometry.py).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import nn

from myodyssey.body.kinematics import Kinematics
from myodyssey.body.muscles import Muscles


class MuscleGeometry(nn.Module):
    """MLP from the independent joint angles to tendon lengths and moment arms.

    Args:
        kinematics: joints of the body. Inputs are scaled by the independent joint ranges.
        n_muscles: number of muscles.
        pairs: [P, 2] (muscle index, independent joint index) of every moment arm that is ever non-zero.
        hidden: width of the hidden layers.
        depth: number of hidden layers.
    """

    def __init__(self, kinematics: Kinematics, n_muscles: int, pairs: torch.Tensor, hidden: int = 512,
                 depth: int = 3):
        super().__init__()
        self.n_muscles = n_muscles
        self.n_independent = kinematics.n_independent
        low = kinematics.q_low[kinematics.independent_cols]
        high = kinematics.q_high[kinematics.independent_cols]
        self.register_buffer("pairs", pairs.clone())
        self.register_buffer("q_center", 0.5 * (low + high))
        self.register_buffer("q_half_range", 0.5 * (high - low))
        # output scales, set from the fitting data by set_scales
        self.register_buffer("length_mean", torch.zeros(n_muscles))
        self.register_buffer("length_std", torch.ones(n_muscles))
        self.register_buffer("arm_mean", torch.zeros(len(pairs)))
        self.register_buffer("arm_std", torch.ones(len(pairs)))
        layers, width = [], self.n_independent
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        layers.append(nn.Linear(width, n_muscles + len(pairs)))
        self.net = nn.Sequential(*layers)

    def set_scales(self, lengths: torch.Tensor, arms: torch.Tensor, floor: float = 2e-3) -> None:
        """Output normalization from fitting targets: lengths [N, n_muscles] and moment arms [N, P]."""
        self.length_mean.copy_(lengths.mean(0))
        self.length_std.copy_(lengths.std(0).clamp(min=floor))
        self.arm_mean.copy_(arms.mean(0))
        self.arm_std.copy_(arms.std(0).clamp(min=floor))

    def forward_normalized(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalized lengths [N, n_muscles] and moment arms [N, P] (the fitting targets)."""
        y = self.net((q - self.q_center) / self.q_half_range)
        return y[:, :self.n_muscles], y[:, self.n_muscles:]

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tendon lengths [N, n_muscles] and moment arms on the pairs [N, P] at independent joint angles q."""
        length, arm = self.forward_normalized(q)
        return length * self.length_std + self.length_mean, arm * self.arm_std + self.arm_mean

    def gather(self, jacobian: torch.Tensor) -> torch.Tensor:
        """Moment arms on the pairs [N, P] from a dense tendon Jacobian [N, n_muscles, n_independent]."""
        return jacobian[:, self.pairs[:, 0], self.pairs[:, 1]]

    def dense(self, arms: torch.Tensor) -> torch.Tensor:
        """Dense tendon Jacobian dl/dq [N, n_muscles, n_independent] from the moment arms on the pairs."""
        jacobian = arms.new_zeros(arms.shape[0], self.n_muscles, self.n_independent)
        jacobian[:, self.pairs[:, 0], self.pairs[:, 1]] = arms
        return jacobian

    def tendon_velocity(self, arms: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """Tendon velocities J qd [N, n_muscles]."""
        v = arms * qd[:, self.pairs[:, 1]]
        return v.new_zeros(v.shape[0], self.n_muscles).index_add(1, self.pairs[:, 0], v)

    def joint_torque(self, arms: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        """Generalized force J^T F [N, n_independent] of muscle forces F [N, n_muscles]."""
        t = arms * force[:, self.pairs[:, 0]]
        return t.new_zeros(t.shape[0], self.n_independent).index_add(1, self.pairs[:, 1], t)

    def torque_matrix(self, muscles: Muscles, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """Joint torque per unit activation B [N, n_muscles, n_independent], so that tau = B^T a at state (q, qd).

        B is the moment arm times the active muscle force at full activation. The passive force does not depend
        on activation and is left out.
        """
        length, arms = self(q)
        velocity = self.tendon_velocity(arms, qd)
        active = muscles.force(torch.ones_like(length), length, velocity) \
            - muscles.force(torch.zeros_like(length), length, velocity)
        return active[..., None] * self.dense(arms)


class TendonReader:
    """Tendon lengths and moment arms of the muscles as computed by the simulator.

    Reads the MuJoCo Warp data after a forward pass and folds the joint coupling into the moment arms, so that
    they are taken with respect to the independent joints like the outputs of MuscleGeometry.

    Args:
        model: compiled MuJoCo model of the simulation.
        kinematics: joints of the body.
        muscles: muscles of the body.
    """

    def __init__(self, model: mujoco.MjModel, kinematics: Kinematics, muscles: Muscles):
        device = kinematics.device
        nonzeros_per_row = np.asarray(model.ten_J_rownnz)
        self.rows = torch.as_tensor(np.repeat(np.arange(model.ntendon), nonzeros_per_row), device=device)
        self.cols = torch.as_tensor(np.asarray(model.ten_J_colind), device=device)
        self.n_tendons, self.nv, self.n_nonzero = model.ntendon, model.nv, int(nonzeros_per_row.sum())
        self.kinematics = kinematics
        self.tendon_ids = muscles.tendon_ids

    def read(self, data, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lengths [N, n_muscles] and moment arms [N, n_muscles, n_independent] at the state in `data`.

        Args:
            data: MuJoCo Warp data (torch views) after a forward pass.
            q: [N, n_independent] independent joint angles of that state.
        """
        kin = self.kinematics
        jacobian = torch.zeros(q.shape[0], self.n_tendons, self.nv, device=q.device)
        jacobian[:, self.rows, self.cols] = data.ten_J[:, :self.n_nonzero]
        jacobian = jacobian[:, self.tendon_ids][:, :, kin.qvel_adr]
        return data.ten_length[:, self.tendon_ids].clone(), jacobian @ kin.coupling_jacobian(q)
