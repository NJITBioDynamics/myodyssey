"""Hill-type muscles of a compiled MuJoCo model, as torch functions.

Activation dynamics follow mju_muscleDynamics without smoothing and are integrated with Euler steps over the
physics substeps of one control step. The muscle force is the MuJoCo gain times the activation plus the
passive bias, with the force-length and force-velocity curves of mju_muscleGain and mju_muscleBias.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch


class Muscles:
    """Activation dynamics and forces of the muscles named by `prefix` in a compiled model.

    Args:
        model: compiled MuJoCo model. Every actuator of the body must be a MuJoCo muscle on a tendon.
        device: torch device of all tensors.
        prefix: name prefix of the body's elements in the model.
    """

    def __init__(self, model: mujoco.MjModel, device: str | torch.device, prefix: str = ""):
        self.device = torch.device(device)
        f32 = dict(dtype=torch.float32, device=self.device)
        m = model
        ids = [i for i in range(m.nu) if m.actuator(i).name.startswith(prefix)]
        for i in ids:
            assert m.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_MUSCLE
            assert m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON
            assert m.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_MUSCLE
            assert m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_MUSCLE
            assert not m.actuator_forcelimited[i]
            assert abs(m.actuator_dynprm[i, 2]) < 1e-12, "smoothed activation dynamics are not supported"
            assert abs(m.actuator_gear[i, 0] - 1.0) < 1e-12
        self.n = len(ids)
        self.tendon_ids = torch.as_tensor([m.actuator_trnid[i, 0] for i in ids], device=self.device)
        self.physics_dt = float(m.opt.timestep)

        gain = np.stack([m.actuator_gainprm[i, :9] for i in ids])
        bias = np.stack([m.actuator_biasprm[i, :9] for i in ids])
        assert (gain[:, 2] > 0).all() and (bias[:, 2] > 0).all(), "peak forces must be given explicitly"
        length_range = np.stack([m.actuator_lengthrange[i] for i in ids])

        def length_scale(prm: np.ndarray) -> np.ndarray:
            return (length_range[:, 1] - length_range[:, 0]) / np.maximum(1e-15, prm[:, 1] - prm[:, 0])

        self.tau_act = torch.as_tensor([m.actuator_dynprm[i, 0] for i in ids], **f32)
        self.tau_deact = torch.as_tensor([m.actuator_dynprm[i, 1] for i in ids], **f32)
        self.length_min = torch.as_tensor(length_range[:, 0], **f32)
        # active (gain) curve
        self.range0 = torch.as_tensor(gain[:, 0], **f32)
        self.length_scale = torch.as_tensor(length_scale(gain), **f32)
        self.peak_force = torch.as_tensor(gain[:, 2], **f32)
        self.lmin = torch.as_tensor(gain[:, 4], **f32)
        self.lmax = torch.as_tensor(gain[:, 5], **f32)
        self.vmax = torch.as_tensor(gain[:, 6], **f32)
        self.fvmax = torch.as_tensor(gain[:, 8], **f32)
        # passive (bias) curve, with its own parameters
        self.passive_range0 = torch.as_tensor(bias[:, 0], **f32)
        self.passive_length_scale = torch.as_tensor(length_scale(bias), **f32)
        self.passive_peak_force = torch.as_tensor(bias[:, 2], **f32)
        self.passive_lmax = torch.as_tensor(bias[:, 5], **f32)
        self.passive_fpmax = torch.as_tensor(bias[:, 7], **f32)

    def activation_substeps(self, act: torch.Tensor, ctrl: torch.Tensor, n_substeps: int) -> list[torch.Tensor]:
        """Activations at the start of every physics substep and after the last one.

        Args:
            act: [N, n] activations at the start of the control step.
            ctrl: [N, n] excitations, clipped to [0, 1].
            n_substeps: physics steps per control step.

        Returns:
            n_substeps + 1 tensors [N, n], the first one being `act`.
        """
        u = ctrl.clamp(0.0, 1.0)
        out = [act]
        for _ in range(n_substeps):
            a = act.clamp(0.0, 1.0)
            delta = u - act
            tau = torch.where(delta > 0, self.tau_act * (0.5 + 1.5 * a), self.tau_deact / (0.5 + 1.5 * a))
            act = act + self.physics_dt * delta / tau.clamp(min=1e-15)
            out.append(act)
        return out

    def normalized_length(self, length: torch.Tensor) -> torch.Tensor:
        """Normalized fibre length of the active curve, 1 at the optimal length."""
        return self.range0 + (length - self.length_min) / self.length_scale

    def force(self, act: torch.Tensor, length: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """Actuator force [N, n] of every muscle, negative when the muscle pulls."""
        L = self.normalized_length(length)
        V = velocity / (self.length_scale * self.vmax)
        lmin, lmax = self.lmin, self.lmax
        a = 0.5 * (lmin + 1)
        b = 0.5 * (1 + lmax)
        x1 = (L - lmin) / (a - lmin)
        x2 = (1 - L) / (1 - a)
        x3 = (L - 1) / (b - 1)
        x4 = (lmax - L) / (lmax - b)
        force_length = torch.where(
            L <= a, 0.5 * x1 * x1,
            torch.where(L <= 1, 1 - 0.5 * x2 * x2,
                        torch.where(L <= b, 1 - 0.5 * x3 * x3, 0.5 * x4 * x4)))
        force_length = torch.where((L < lmin) | (L > lmax), torch.zeros_like(force_length), force_length)
        y = self.fvmax - 1
        force_velocity = torch.where(
            V <= -1, torch.zeros_like(V),
            torch.where(V <= 0, (V + 1) ** 2,
                        torch.where(V <= y, self.fvmax - (y - V) ** 2 / y, self.fvmax)))
        Lp = self.passive_range0 + (length - self.length_min) / self.passive_length_scale
        bp = 0.5 * (1 + self.passive_lmax)
        xp1 = (Lp - 1) / (bp - 1)
        xp2 = (Lp - bp) / (bp - 1)
        force_passive = torch.where(
            Lp <= 1, torch.zeros_like(Lp),
            torch.where(Lp <= bp, 0.5 * xp1 * xp1, 0.5 + xp2)) * self.passive_fpmax
        return -self.peak_force * force_length * force_velocity * act - self.passive_peak_force * force_passive
