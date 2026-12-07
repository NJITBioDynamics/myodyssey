"""Perturbed reference motions: pose errors, lag and drift in the reference the policy observes (terrain stage).

In a perturbed episode the policy observes a perturbed pose passed through the forward kinematics of the body,
so that body positions, joint angles and joint velocities of the reference stay consistent. Reward, termination
and the critic keep the clean reference. With scale s and motion time t:

    q'(t)          = clamp(q(t'') + s dq(tau), joint limits)       (independent joints; the others follow)
    root_quat'(t)  = rot(s [tilt_x, tilt_y, yaw(tau) - yaw(tau0)]) * root_quat(t'')
    root_pos'(t)   = root_pos(t'') + s [dx(tau) - dx(tau0), dy(tau) - dy(tau0), dz(tau)]
    t''            = t - s lag(tau)       (held frames: the reference stays at an earlier frame for a moment)
    tau = u + t, tau0 = u + t_spawn       (root and heading drift start at zero at the start of the episode)

dq per joint group is a per-episode bias plus slow and fast Ornstein-Uhlenbeck processes plus white jitter at
30 Hz, plus short bursts on one limb chain and rare sustained implausible poses. The perturbation is
a deterministic function of an episode perturbation id (profile, offset u, scale s, spawn time) and the motion
time, read from a precomputed bank of profiles, so that the policy sees the same perturbed reference in the
simulator and in the imagined rollouts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from myodyssey.body import Kinematics
from myodyssey.body.rotations import quat_from_rotvec, quat_mul
from myodyssey.env.motions import MotionLibrary

DEG = math.pi / 180.0
JOINT_GROUPS = {
    "spine": ["flex_extension", "lat_bending", "axial_rotation"],
    "shoulder": ["elv_angle_r", "shoulder_elv_r", "shoulder_rot_r", "elv_angle_l", "shoulder_elv_l", "shoulder_rot_l"],
    "elbow_forearm": ["elbow_flex_r", "pro_sup_r", "elbow_flex_l", "pro_sup_l"],
    "wrist": ["deviation_r", "flexion_r", "deviation_l", "flexion_l"],
    "hip": ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "hip_flexion_l", "hip_adduction_l", "hip_rotation_l"],
    "knee": ["knee_angle_r", "knee_angle_l"],
    "ankle_foot": ["ankle_angle_r", "subtalar_angle_r", "mtp_angle_r",
                   "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l"],
}
CHAINS = {
    "arm_r": ["elv_angle_r", "shoulder_elv_r", "shoulder_rot_r", "elbow_flex_r", "pro_sup_r"],
    "arm_l": ["elv_angle_l", "shoulder_elv_l", "shoulder_rot_l", "elbow_flex_l", "pro_sup_l"],
    "leg_r": ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r"],
    "leg_l": ["hip_flexion_l", "hip_adduction_l", "hip_rotation_l", "knee_angle_l"],
    "spine": ["flex_extension", "lat_bending", "axial_rotation"],
}
# channels of the bank: the independent joints, root xy drift, root height, root tilt (2), heading, frame lag
N_JOINTS = sum(len(joints) for joints in JOINT_GROUPS.values())
C_JOINTS, C_XY, C_Z, C_TILT, C_YAW, C_LAG = 0, N_JOINTS, N_JOINTS + 2, N_JOINTS + 3, N_JOINTS + 5, N_JOINTS + 6
N_CHANNELS = N_JOINTS + 7


@dataclass
class PerturbationConfig:
    """Magnitudes at level 1 (degrees unless noted)."""

    profiles: int = 512
    bank_seconds: float = 120.0
    knot_hz: float = 30.0
    seed: int = 12345
    # per joint group: bias SD, slow SD, mid SD, high-frequency SD
    joint_deg: dict = field(default_factory=lambda: {
        "spine": [2.344, 3.629, 1.437, 0.378],
        "shoulder": [10.091, 15.062, 6.752, 2.671],
        "elbow_forearm": [16.25, 12.54, 3.562, 0.816],
        "wrist": [6.158, 5.491, 2.374, 0.371],
        "hip": [2.676, 2.4, 1.062, 0.315],
        "knee": [4.879, 3.109, 1.653, 0.315],
        "ankle_foot": [3.148, 2.007, 0.944, 0.216],
    })
    tau_slow_s: float = 0.7
    tau_mid_s: float = 0.08
    drift_fast_m: float = 0.04
    drift_fast_tau_s: float = 0.3
    drift_slow_m: float = 0.18
    drift_slow_tau_s: float = 10.0
    z_bias_m: float = 0.03
    z_ou_m: float = 0.015
    z_tau_s: float = 1.0
    tilt_bias_deg: float = 2.0
    tilt_ou_deg: float = 2.0
    tilt_tau_s: float = 1.0
    yaw_ou_deg: float = 11.0
    yaw_tau_s: float = 3.0
    yaw_fast_deg: float = 3.0
    yaw_fast_tau_s: float = 0.1
    spike_rate_hz: float = 0.6
    spike_dur_median_s: float = 0.15
    spike_dur_range_s: tuple[float, float] = (0.05, 0.6)
    spike_chain_p: dict = field(default_factory=lambda: {"arm_r": 0.35, "arm_l": 0.35, "leg_r": 0.1, "leg_l": 0.1,
                                                         "spine": 0.1})
    spike_amp_deg: dict = field(default_factory=lambda: {"arm_r": 35.0, "arm_l": 35.0, "leg_r": 15.0, "leg_l": 15.0,
                                                         "spine": 15.0})
    sustained_rate_hz: float = 0.04
    sustained_dur_s: tuple[float, float] = (1.0, 4.0)
    sustained_ramp_s: float = 0.2
    foot_collapse_deg: tuple[float, float] = (4.0, 12.0)
    twist_deg: tuple[float, float] = (15.0, 35.0)
    behind_back_deg: tuple[float, float] = (30.0, 70.0)
    hold_rate_hz: float = 0.1
    hold_dur_s: tuple[float, float] = (0.05, 0.25)
    # per episode: clean with probability p_clean, else a scale drawn uniformly from [scale_low, scale_high]
    p_clean: float = 0.5
    scale_low: float = 0.25
    scale_high: float = 1.25


def _ou(P, K, C, sigma, tau, dt, g):
    """Stationary Ornstein-Uhlenbeck processes [P, K, C]."""
    a = math.exp(-dt / tau)
    b = sigma * math.sqrt(1 - a * a)
    x = torch.empty(P, K, C)
    cur = sigma * torch.randn(P, C, generator=g)
    xi = torch.randn(P, K, C, generator=g)
    for k in range(K):
        cur = a * cur + b * xi[:, k]
        x[:, k] = cur
    return x


def _events(P, K, dt, rate, duration, g):
    """Poisson events of each profile: (profile, first knot, length in knots)."""
    counts = torch.poisson(torch.full((P,), rate * K * dt), generator=g).long().tolist()
    out = []
    for p, n in enumerate(counts):
        for _ in range(n):
            k0 = int(torch.randint(K, (1,), generator=g))
            out.append((p, k0, max(1, int(round(duration() / dt)))))
    return out


class _Draws:
    """Random draws from one CPU generator, in a fixed order (the bank is a function of the seed only)."""

    def __init__(self, seed: int):
        self.g = torch.Generator().manual_seed(seed)

    def normal(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self.g)

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand(1, generator=self.g))

    def coin(self) -> bool:
        return float(torch.rand(1, generator=self.g)) < 0.5

    def integer(self, high: int) -> int:
        return int(torch.randint(high, (1,), generator=self.g))


def build_bank(independent_names: list[str], c: PerturbationConfig) -> torch.Tensor:
    """Noise bank [profiles, knots, N_CHANNELS] at level 1, generated on the CPU from the seed of the config."""
    draws = _Draws(int(c.seed))
    P, dt = int(c.profiles), 1.0 / float(c.knot_hz)
    K = int(round(float(c.bank_seconds) * float(c.knot_hz)))
    ix = {n: i for i, n in enumerate(independent_names)}
    assert set(ix) == {j for js in JOINT_GROUPS.values() for j in js}, independent_names
    g = draws.g
    bank = torch.zeros(P, K, N_CHANNELS)
    for group, joints in JOINT_GROUPS.items():
        cols = [ix[j] for j in joints]
        bias, slow, mid, high = [v * DEG for v in c.joint_deg[group]]
        n = len(cols)
        x = bias * draws.normal(P, 1, n)
        x = x + _ou(P, K, n, slow, c.tau_slow_s, dt, g) + _ou(P, K, n, mid, c.tau_mid_s, dt, g)
        x = x + high * draws.normal(P, K, n)
        bank[:, :, cols] = x
    bank[:, :, C_XY:C_XY + 2] = (_ou(P, K, 2, c.drift_fast_m, c.drift_fast_tau_s, dt, g)
                                 + _ou(P, K, 2, c.drift_slow_m, c.drift_slow_tau_s, dt, g))
    bank[:, :, C_Z] = c.z_bias_m * draws.normal(P, 1) + _ou(P, K, 1, c.z_ou_m, c.z_tau_s, dt, g)[..., 0]
    bank[:, :, C_TILT:C_TILT + 2] = (c.tilt_bias_deg * DEG * draws.normal(P, 1, 2)
                                     + _ou(P, K, 2, c.tilt_ou_deg * DEG, c.tilt_tau_s, dt, g))
    bank[:, :, C_YAW] = (_ou(P, K, 1, c.yaw_ou_deg * DEG, c.yaw_tau_s, dt, g)
                         + _ou(P, K, 1, c.yaw_fast_deg * DEG, c.yaw_fast_tau_s, dt, g))[..., 0]
    _add_bursts(bank, ix, c, draws, dt)
    _add_implausible_poses(bank, ix, c, draws, dt)
    _add_held_frames(bank, c, draws, dt)
    return bank


def _add_bursts(bank: torch.Tensor, ix: dict, c: PerturbationConfig, draws: _Draws, dt: float) -> None:
    """Short bursts of implausible frames: a Hann window on every joint of one limb chain."""
    P, K = bank.shape[:2]
    chains, probability = list(c.spike_chain_p), torch.tensor(list(c.spike_chain_p.values()))
    low, high = c.spike_dur_range_s

    def duration():
        return min(max(c.spike_dur_median_s * math.exp(0.5 * float(draws.normal(1))), low), high)

    for p, k0, L in _events(P, K, dt, c.spike_rate_hz, duration, draws.g):
        chain = chains[int(torch.multinomial(probability, 1, generator=draws.g))]
        cols = [ix[j] for j in CHAINS[chain]]
        window = torch.hann_window(L + 2, periodic=False)[1:-1]
        knots = (k0 + torch.arange(L)) % K
        amplitude = c.spike_amp_deg[chain] * DEG * draws.normal(len(cols))
        bank[p, knots[:, None], torch.tensor(cols)[None]] += window[:, None] * amplitude[None]


def _add_implausible_poses(bank: torch.Tensor, ix: dict, c: PerturbationConfig, draws: _Draws, dt: float) -> None:
    """Rare sustained implausible poses with ramped (trapezoid) onsets: feet collapsed together, the torso
    twisted against the legs, or one arm far off."""
    P, K = bank.shape[:2]
    for p, k0, L in _events(P, K, dt, c.sustained_rate_hz, lambda: draws.uniform(*c.sustained_dur_s), draws.g):
        ramp = max(1, int(round(c.sustained_ramp_s / dt)))
        t = torch.arange(L).float()
        window = torch.clamp(torch.minimum((t + 1) / ramp, (L - t) / ramp), max=1.0)
        knots = (k0 + torch.arange(L)) % K
        kind = draws.integer(3)
        if kind == 0:  # both hips adducted
            a = draws.uniform(*c.foot_collapse_deg) * DEG
            for j in ("hip_adduction_r", "hip_adduction_l"):
                bank[p, knots, ix[j]] += window * a
        elif kind == 1:  # spine rotation, legs (root heading) half the other way
            a = draws.uniform(*c.twist_deg) * DEG * (1 if draws.coin() else -1)
            bank[p, knots, ix["axial_rotation"]] += window * a
            bank[p, knots, C_YAW] -= 0.5 * window * a
        else:  # one shoulder's three angles far off (a hand behind the back)
            side = "r" if draws.coin() else "l"
            for j in (f"elv_angle_{side}", f"shoulder_elv_{side}", f"shoulder_rot_{side}"):
                a = draws.uniform(*c.behind_back_deg) * DEG * (1 if draws.coin() else -1)
                bank[p, knots, ix[j]] += window * a


def _add_held_frames(bank: torch.Tensor, c: PerturbationConfig, draws: _Draws, dt: float) -> None:
    """Held frames: during a hold the frame lag grows, so the reference stays at the frame where it began."""
    P, K = bank.shape[:2]
    for p, k0, L in _events(P, K, dt, c.hold_rate_hz, lambda: draws.uniform(*c.hold_dur_s), draws.g):
        knots = (k0 + torch.arange(L)) % K
        bank[p, knots, C_LAG] = torch.maximum(bank[p, knots, C_LAG], torch.arange(L).float() * dt)


class ReferencePerturbation:
    """The noise bank and the perturbed reference of episodes with given perturbation ids.

    A perturbation id [4] is (profile, offset u in s, scale s, spawn time); scale 0 is the clean reference.
    """

    def __init__(self, kinematics: Kinematics, motions: MotionLibrary, config: PerturbationConfig | None = None):
        self.config = c = config or PerturbationConfig()
        self.kinematics, self.motions = kinematics, motions
        device = kinematics.device
        self.bank = build_bank(kinematics.independent_names, c).to(device)
        self.n_profiles, self.n_knots = self.bank.shape[:2]
        self.flat_bank = self.bank.reshape(-1, N_CHANNELS)
        self.period = self.n_knots / c.knot_hz
        self.root_pos = torch.as_tensor(motions.root_pos, device=device)
        self.root_quat = torch.as_tensor(motions.root_quat, device=device)
        cols = kinematics.independent_cols
        self.q_low, self.q_high = kinematics.q_low[cols], kinematics.q_high[cols]
        self.generator = torch.Generator(device=device).manual_seed(int(c.seed) + 1)

    def sample_ids(self, spawn_time: torch.Tensor) -> torch.Tensor:
        """New perturbation ids [n, 4] for episodes starting at motion times spawn_time [n]: a clean episode with
        probability p_clean, otherwise a scale drawn uniformly from [scale_low, scale_high]."""
        g, c, device = self.generator, self.config, spawn_time.device
        n = spawn_time.shape[0]
        profile = torch.randint(self.n_profiles, (n,), generator=g, device=device).float()
        offset = torch.rand(n, generator=g, device=device) * self.period
        s = c.scale_low + (c.scale_high - c.scale_low) * torch.rand(n, generator=g, device=device)
        s = torch.where(torch.rand(n, generator=g, device=device) < c.p_clean, torch.zeros_like(s), s)
        return torch.stack([profile, offset, s, spawn_time.float()], 1)

    def lookup(self, ids: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Bank values [n, N_CHANNELS] at motion times t, interpolated between knots (the profile wraps around)."""
        tau = torch.remainder(ids[:, 1] + t, self.period) * self.config.knot_hz
        k0 = tau.floor().long().clamp(max=self.n_knots - 1)
        w = (tau - k0.float())[:, None]
        k1 = (k0 + 1) % self.n_knots
        base = ids[:, 0].long() * self.n_knots
        return self.flat_bank[base + k0] * (1 - w) + self.flat_bank[base + k1] * w

    def perturbed_pose(self, clip: torch.Tensor, t: torch.Tensor, ids: torch.Tensor, at_spawn: torch.Tensor):
        """Perturbed (root position, root orientation, all joint angles) at motion times t."""
        m = self.motions
        s = ids[:, 2:3]
        d = self.lookup(ids, t)
        frame = m.position(clip, (t - s[:, 0] * d[:, C_LAG]).clamp(min=0.0))
        root_pos = m.lerp(self.root_pos, frame)
        root_quat = m.nlerp(self.root_quat, frame)
        q = m.lerp(m.joint_pos_t, frame)[:, self.kinematics.independent_cols]
        # the joint limits bound the noise only: a clean reference outside a limit keeps its value
        q = (q + s * d[:, C_JOINTS:C_JOINTS + N_JOINTS]).clamp(torch.minimum(self.q_low, q),
                                                                torch.maximum(self.q_high, q))
        tilt_yaw = torch.stack([d[:, C_TILT], d[:, C_TILT + 1], d[:, C_YAW] - at_spawn[:, C_YAW]], 1) * s
        shift = torch.stack([d[:, C_XY] - at_spawn[:, C_XY], d[:, C_XY + 1] - at_spawn[:, C_XY + 1], d[:, C_Z]], 1) * s
        return root_pos + shift, quat_mul(quat_from_rotvec(tilt_yaw), root_quat), self.kinematics.expand(q)

    @torch.no_grad()
    def perturbed_reference(self, clip: torch.Tensor, times: list[torch.Tensor], offset: torch.Tensor,
                            ids: torch.Tensor, tracked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tracked-body positions [M, n, B, 3] (shifted by offset) and joint angles [M, n, J] at M times [n]."""
        M, n = len(times), clip.shape[0]
        ids_m = ids.repeat(M, 1)
        at_spawn = self.lookup(ids, ids[:, 3]).repeat(M, 1)
        root_pos, root_quat, q = self.perturbed_pose(clip.repeat(M), torch.cat(times), ids_m, at_spawn)
        fk = self.kinematics.forward(root_pos, root_quat, q)
        pos = fk["xpos"][:, tracked].reshape(M, n, -1, 3) + offset[None, :, None]
        return pos, q.reshape(M, n, -1)

