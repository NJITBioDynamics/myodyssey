"""Hybrid world model: analytic muscles and a learned skeletal step.

One control step from state s and muscle excitation u:

    act_k   activation after k physics substeps (MuJoCo activation dynamics, exact)
    l, J    tendon lengths and moment arms at the current posture (muscle-path surrogate)
    F       muscle forces at the mean substep activation, with tendon velocity J qd (MuJoCo muscle curves;
            the force is linear in the activation, so this equals the mean force over the step)
    tau     J^T F, the muscle torque on the independent joints
    ds      MLP(proprioception(s), tau): everything else (skeleton, contacts, joint limits, gravity)
    s'      s (+) ds, with act' = act_K

ds is predicted in the heading frame of the root as normalized deltas of the root position (3), the root
rotation vector in the root frame (3), the joint angles, the root linear velocity (3), the root angular velocity
(3) and the joint velocities.
"""

from __future__ import annotations

import torch
from torch import nn

from myodyssey.body import Kinematics, MuscleGeometry, Muscles
from myodyssey.body.rotations import quat_conj, quat_from_rotvec, quat_mul, rotvec_from_quat
from myodyssey.learning.features import proprioception, proprioception_dim
from myodyssey.learning.networks import RunningNorm, first_layer_with_extra, mlp, zero_linear


class WorldModel(nn.Module):
    """Predicts the next body state from the current state and the muscle excitations.

    Args:
        kinematics: joints and bodies of the body model.
        muscles: muscles of the body model.
        geometry: fitted muscle-path surrogate. It is stored with the model but never trained here.
        bodies: indices of the bodies whose positions and velocities are network inputs.
        hidden: width of the hidden layers.
        depth: number of hidden layers.
        n_substeps: physics steps per control step.
        extra_inputs: size of an optional extra input (the terrain heightmap), which enters the first layer through
            a bias-free linear map that starts at zero.
    """

    def __init__(self, kinematics: Kinematics, muscles: Muscles, geometry: MuscleGeometry, bodies: torch.Tensor,
                 hidden: int = 4096, depth: int = 3, n_substeps: int = 5, extra_inputs: int = 0):
        super().__init__()
        self.kinematics, self.muscles, self.n_substeps = kinematics, muscles, n_substeps
        self.geometry = geometry
        geometry.requires_grad_(False)
        self.register_buffer("bodies", bodies.clone(), persistent=False)
        n_q = kinematics.n_independent
        self.out_dim = 12 + 2 * n_q
        in_dim = proprioception_dim(n_q, len(bodies)) + n_q  # + the muscle torque
        self.input_norm = RunningNorm(in_dim)
        self.output_norm = RunningNorm(self.out_dim, floor=1e-5)
        self.net = mlp(in_dim, hidden, self.out_dim, depth)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.extra = zero_linear(extra_inputs, hidden) if extra_inputs else None

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Parameters of the learned skeletal step (the geometry surrogate is fitted beforehand)."""
        return list(self.net.parameters()) + (list(self.extra.parameters()) if self.extra is not None else [])

    def muscle_torque(self, state: dict[str, torch.Tensor],
                      excitation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Activation at the end of the step [N, n_muscles] and the mean muscle torque over it [N, n_independent]."""
        acts = self.muscles.activation_substeps(state["act"], excitation, self.n_substeps)
        act_mean = torch.stack(acts[:-1]).mean(0)
        length, arms = self.geometry(state["q"])
        velocity = self.geometry.tendon_velocity(arms, state["qd"])
        force = self.muscles.force(act_mean, length, velocity)
        return acts[-1], self.geometry.joint_torque(arms, force)

    def features(self, state: dict[str, torch.Tensor], fk: dict[str, torch.Tensor],
                 torque: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Network input [N, in_dim] and the heading frame [N, 3, 3]."""
        p = proprioception(state, fk, self.bodies)
        x = torch.cat([p["height"], p["tilt"], p["lin_vel"], state["root_ang_vel"], state["q"], state["qd"],
                       p["body_pos"], p["body_vel"], torque], dim=1)
        return x, p["heading"]

    def delta(self, state: dict[str, torch.Tensor], next_state: dict[str, torch.Tensor],
              heading: torch.Tensor) -> torch.Tensor:
        """Unnormalized delta [N, out_dim] that carries `state` to `next_state` (the training target)."""
        to_heading = heading.transpose(1, 2)
        dp = (to_heading @ (next_state["root_pos"] - state["root_pos"])[..., None]).squeeze(-1)
        dr = rotvec_from_quat(quat_mul(quat_conj(state["root_quat"]), next_state["root_quat"]))
        dv = (to_heading @ (next_state["root_lin_vel"] - state["root_lin_vel"])[..., None]).squeeze(-1)
        return torch.cat([dp, dr, next_state["q"] - state["q"], dv,
                          next_state["root_ang_vel"] - state["root_ang_vel"], next_state["qd"] - state["qd"]], dim=1)

    def apply_delta(self, state: dict[str, torch.Tensor], delta: torch.Tensor, heading: torch.Tensor,
                    act_next: torch.Tensor) -> dict[str, torch.Tensor]:
        """Next state from an unnormalized delta (inverse of `delta`)."""
        n_q = self.kinematics.n_independent
        dp, dr = delta[:, 0:3], delta[:, 3:6]
        dq = delta[:, 6:6 + n_q]
        dv = delta[:, 6 + n_q:9 + n_q]
        dw = delta[:, 9 + n_q:12 + n_q]
        dqd = delta[:, 12 + n_q:12 + 2 * n_q]
        quat = quat_mul(state["root_quat"], quat_from_rotvec(dr))
        return {
            "root_pos": state["root_pos"] + (heading @ dp[..., None]).squeeze(-1),
            "root_quat": quat / quat.norm(dim=-1, keepdim=True),
            "q": state["q"] + dq,
            "root_lin_vel": state["root_lin_vel"] + (heading @ dv[..., None]).squeeze(-1),
            "root_ang_vel": state["root_ang_vel"] + dw,
            "qd": state["qd"] + dqd,
            "act": act_next,
        }

    def step(self, state: dict[str, torch.Tensor], fk: dict[str, torch.Tensor], excitation: torch.Tensor,
             terrain: torch.Tensor | None = None) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Predicted next state and the heading frame of `state`. `terrain`: the heightmap input, if any."""
        act_next, torque = self.muscle_torque(state, excitation)
        x, heading = self.features(state, fk, torque)
        inputs = x if terrain is None else torch.cat([x, terrain], 1)
        y = first_layer_with_extra(self.net, self.input_norm, self.extra, inputs, x.shape[1])
        delta = y * self.output_norm.std + self.output_norm.mean
        return self.apply_delta(state, delta, heading, act_next), heading
