"""The tracking task as differentiable torch functions of (state, reference).

The same functions score simulated states and world-model predictions: the reference at any clip time, the
reward, the tracking deviation that ends an episode, and the policy observation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from myodyssey.body import Kinematics, MuscleGeometry, Muscles
from myodyssey.body.model import TRACKED_BODIES
from myodyssey.env.motions import MotionLibrary
from myodyssey.env.terrain import Heightmap
from myodyssey.learning.features import proprioception, proprioception_dim

if TYPE_CHECKING:
    from myodyssey.learning.reference_perturbation import ReferencePerturbation

OBSERVED_BODIES = (
    "pelvis", "lumbar3", "torso", "thorax", "head",
    *(f"{b}_{s}" for s in ("r", "l") for b in ("scapula", "humerus", "ulna", "radius", "lunate", "thirdmc")),
    *(f"{b}_{s}" for s in ("r", "l") for b in ("femur", "tibia", "talus", "calcn", "toes", "patella")),
)  # fmt: skip
REWARD_JOINTS = (
    *(f"{j}_{s}" for s in ("r", "l")
      for j in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle")),
    "flex_extension", "lat_bending", "axial_rotation",
    *(f"{j}_{s}" for s in ("r", "l")
      for j in ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flex", "pro_sup", "deviation", "flexion")),
)  # fmt: skip


@dataclass
class RewardConfig:
    """Weights and sharpness of the reward terms. Every term is multiplied by the control step dt."""

    body_pos: float = 0.5  # exp(-k |root-relative body position error|^2)
    body_pos_k: float = 200.0
    body_vel: float = 0.05  # exp(-k |root-relative body velocity error|^2)
    body_vel_k: float = 5.0
    joint_pos: float = 0.4  # exp(-k |joint angle error|^2) over REWARD_JOINTS
    joint_pos_k: float = 20.0
    joint_vel: float = 0.05  # exp(-k |joint velocity error|^2) over all joints
    joint_vel_k: float = 1.0
    effort: float = -0.1  # mean squared excitation
    action_rate: float = -3.0  # mean squared change of the action between steps
    joint_acceleration: float = -3e-5  # mean squared joint acceleration (rad/s^2)


@dataclass
class TaskConfig:
    reward: RewardConfig = field(default_factory=RewardConfig)
    termination_distance: float = 0.3  # mean tracked-body distance (m) that ends an episode
    lookahead: tuple[int, ...] = (1, 2, 5, 10, 20, 40)  # future reference frames observed, in control steps
    velocity_horizon: float = 0.2  # reference joint velocities are forward differences over this time (s)


class TrackingTask:
    """Reference lookup, reward, termination and observation.

    Args:
        kinematics, muscles, geometry: the body model.
        motions: reference motions.
        dt: control step (s).
        config: task settings.
        heightmap: terrain heightmap appended to the observation (terrain stage), or None.
    """

    def __init__(self, kinematics: Kinematics, muscles: Muscles, geometry: MuscleGeometry, motions: MotionLibrary,
                 dt: float, config: TaskConfig | None = None, heightmap: Heightmap | None = None):
        self.kinematics, self.muscles, self.geometry, self.motions = kinematics, muscles, geometry, motions
        self.heightmap = heightmap
        self.config = config or TaskConfig()
        self.dt = dt
        assert tuple(motions.body_names) == TRACKED_BODIES, motions.body_names
        self.tracked = kinematics.body_index(TRACKED_BODIES)
        self.observed = kinematics.body_index(OBSERVED_BODIES)
        self.reward_joints = kinematics.joint_index(REWARD_JOINTS)
        self.independent = kinematics.independent_cols

    @property
    def obs_dim(self) -> int:
        n_q, n_tracked = self.kinematics.n_independent, len(TRACKED_BODIES)
        own = proprioception_dim(n_q, len(OBSERVED_BODIES)) + n_q  # + the activations' joint torque
        reference = 3 * n_tracked + 1 + n_q + len(self.config.lookahead) * (3 * n_tracked + n_q)
        return own + reference + n_q + self.terrain_dim  # + the previous excitations' joint torque

    @property
    def terrain_dim(self) -> int:
        return self.heightmap.dim if self.heightmap is not None else 0

    def terrain(self, state: dict[str, torch.Tensor], clip: torch.Tensor) -> torch.Tensor | None:
        """Heightmap around the body of each state on its clip's terrain, or None without terrain."""
        if self.heightmap is None:
            return None
        return self.heightmap(state["root_pos"], state["root_quat"], clip)

    # -- reference ---------------------------------------------------------------------------------------------
    def reference(self, clip: torch.Tensor, t: torch.Tensor, offset: torch.Tensor) -> dict[str, torch.Tensor]:
        """Reference at clip time t [N]: tracked-body positions (shifted by `offset` [N, 3]) and velocities,
        joint angles and joint velocities (forward difference over `velocity_horizon`)."""
        m = self.motions
        horizon = self.config.velocity_horizon
        now = m.position(clip, t)
        joint_pos = m.lerp(m.joint_pos_t, now)
        return {
            "pos": m.lerp(m.body_pos_t, now) + offset[:, None],
            "vel": m.lerp(m.body_vel_t, now),
            "joint_pos": joint_pos,
            "joint_vel": (m.lerp(m.joint_pos_t, m.position(clip, t + horizon)) - joint_pos) / horizon,
        }

    def forward_kinematics(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Body frames and velocities of a state, with the full joint angles and velocities."""
        q, qd = self.kinematics.expand(state["q"], state["qd"])
        fk = self.kinematics.forward(state["root_pos"], state["root_quat"], q, state["root_lin_vel"],
                                     state["root_ang_vel"], qd)
        fk["q_full"], fk["qd_full"] = q, qd
        return fk

    # -- reward and termination ----------------------------------------------------------------------------------
    def reward(self, fk: dict[str, torch.Tensor], ref: dict[str, torch.Tensor],
               excitation: torch.Tensor) -> torch.Tensor:
        """Tracking reward of a state minus the effort of the excitations that led to it, times dt."""
        w = self.config.reward
        pos = fk["xpos"][:, self.tracked]
        vel = fk["vcom"][:, self.tracked]
        dp = (ref["pos"] - ref["pos"][:, :1]) - (pos - pos[:, :1])
        dv = (ref["vel"] - ref["vel"][:, :1]) - (vel - vel[:, :1])
        dq = fk["q_full"][:, self.reward_joints] - ref["joint_pos"][:, self.reward_joints]
        dqd = fk["qd_full"] - ref["joint_vel"]
        terms = (
            w.body_pos * torch.exp(-w.body_pos_k * dp.pow(2).mean((-1, -2))),
            w.body_vel * torch.exp(-w.body_vel_k * dv.pow(2).mean((-1, -2))),
            w.joint_pos * torch.exp(-w.joint_pos_k * dq.pow(2).mean(-1)),
            w.joint_vel * torch.exp(-w.joint_vel_k * dqd.pow(2).mean(-1)),
            w.effort * excitation.clamp(0.0, 1.0).pow(2).mean(-1),
        )
        return self.dt * sum(terms)

    def action_rate_penalty(self, action: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        """Penalty on the change of the action between control steps, times dt (added to the reward)."""
        return self.dt * self.config.reward.action_rate * (action - prev_action).pow(2).mean(-1)

    def acceleration_penalty(self, qd: torch.Tensor, prev_qd: torch.Tensor) -> torch.Tensor:
        """Penalty on the joint accelerations over a control step, times dt (added to the reward)."""
        return self.dt * self.config.reward.joint_acceleration * ((qd - prev_qd) / self.dt).pow(2).mean(-1)

    def deviation(self, fk: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean distance of the tracked bodies to the reference (m), world frame."""
        return (fk["xpos"][:, self.tracked] - ref["pos"]).norm(dim=-1).mean(-1)

    def failure_probability(self, fk: dict[str, torch.Tensor], ref: dict[str, torch.Tensor],
                            width: float) -> torch.Tensor:
        """Smooth version of the termination test, sigmoid((deviation - termination_distance) / width)."""
        return torch.sigmoid((self.deviation(fk, ref) - self.config.termination_distance) / width)

    # -- observation --------------------------------------------------------------------------------------------
    def observation(self, state: dict[str, torch.Tensor], fk: dict[str, torch.Tensor], clip: torch.Tensor,
                    t: torch.Tensor, offset: torch.Tensor, prev_excitation: torch.Tensor) -> torch.Tensor:
        """Policy observation [N, obs_dim], in the heading frame of the root.

        The policy sees its own muscles only through the joint torques they produce: B^T a for the current
        activations a and B^T u for the previous excitations u, with B the joint torque per unit activation at
        the current state. Activation patterns with the same joint torques are therefore indistinguishable to it.
        """
        return self.observations(state, fk, clip, t, offset, prev_excitation)[0]

    def observations(self, state: dict[str, torch.Tensor], fk: dict[str, torch.Tensor], clip: torch.Tensor,
                     t: torch.Tensor, offset: torch.Tensor, prev_excitation: torch.Tensor,
                     perturbation: ReferencePerturbation | None = None,
                     perturbation_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Observations with the clean reference and with the perturbed reference of each episode's perturbation
        id (the same as the clean one without perturbation or for clean episodes)."""
        p = proprioception(state, fk, self.observed)
        to_heading = p["to_heading"]
        root = state["root_pos"]

        def relative(x):
            return (to_heading[:, None] @ (x - root[:, None])[..., None]).squeeze(-1)

        def rotate(x):
            return (to_heading[:, None] @ x[..., None]).squeeze(-1)

        B = self.geometry.torque_matrix(self.muscles, state["q"], state["qd"])
        own = [p["height"], p["tilt"], p["lin_vel"], state["root_ang_vel"], state["q"], state["qd"],
               torch.einsum("nmj,nm->nj", B, state["act"]), p["body_pos"], p["body_vel"]]
        now = self.reference(clip, t, offset)
        tracked = fk["xpos"][:, self.tracked]
        clean = [rotate(now["pos"] - tracked).flatten(1), now["pos"][:, 0, 2:3], now["joint_vel"][:, self.independent]]
        for k in self.config.lookahead:
            future = self.reference(clip, t + k * self.dt, offset)
            clean += [relative(future["pos"]).flatten(1), future["joint_pos"][:, self.independent]]
        tail = [torch.einsum("nmj,nm->nj", B, prev_excitation)]
        if self.heightmap is not None:
            tail.append(self.terrain(state, clip))
        clean_obs = torch.cat(own + clean + tail, dim=1)
        if perturbation is None:
            return clean_obs, clean_obs

        horizon = self.config.velocity_horizon
        times = [t] + [t + k * self.dt for k in self.config.lookahead] + [t + horizon]
        pos, q = perturbation.perturbed_reference(clip, times, offset, perturbation_ids, self.tracked)
        perturbed = [rotate(pos[0] - tracked).flatten(1), pos[0][:, 0, 2:3],
                     ((q[-1] - q[0]) / horizon)[:, self.independent]]
        for i in range(len(self.config.lookahead)):
            perturbed += [relative(pos[1 + i]).flatten(1), q[1 + i][:, self.independent]]
        is_perturbed = (perturbation_ids[:, 2] > 0)[:, None]
        perturbed = [torch.where(is_perturbed, a, b) for a, b in zip(perturbed, clean)]
        return clean_obs, torch.cat(own + perturbed + tail, dim=1)
