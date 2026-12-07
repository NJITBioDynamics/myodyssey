"""Reference motions: retargeted clips stored frame by frame and queried at any time by linear interpolation.

A motion file (npz) holds all clips of a dataset back to back:

    fps              ()           frame rate of the stored frames
    clip_names       [C]          clip identifiers
    clip_starts      [C]          index of the first frame of each clip
    clip_frames      [C]          number of frames of each clip
    clip_lengths     [C]          duration of each clip in seconds, (clip_frames - 1) / fps
    sample_weight    [C]          relative probability of starting an episode in each clip
    keep_airborne    [C]          the clip may start in flight (spawn without lowering the feet to the ground)
    joint_names      [J]          names of the hinge and slide joints of the model
    joint_pos        [F, J]       joint angles
    root_pos         [F, 3]       root position (world frame)
    root_quat        [F, 4]       root orientation (wxyz)
    root_lin_vel     [F, 3]       root linear velocity (world frame)
    body_names       [B]          names of the tracked bodies
    body_pos         [F, B, 3]    positions of the tracked bodies (world frame)
    body_vel         [F, B, 3]    center-of-mass velocities of the tracked bodies (world frame)
    terrain_boxes    [C, K, 8]    optional: boxes of each clip (x, y, z, half sizes, yaw, pitch); unused slots are
                                  parked at z = -50 m with half sizes 0.01 m
    is_terrain       [C]          optional: the clip is played on its boxes (the others on flat ground)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class FramePosition:
    """Where query times fall between two stored frames (torch tensors on the GPU, numpy arrays on the host)."""

    below: torch.Tensor | np.ndarray  # [N] global index of the frame at or before the time
    above: torch.Tensor | np.ndarray  # [N] global index of the next frame (the same frame at the end of a clip)
    weight: torch.Tensor | np.ndarray  # [N] interpolation weight of the frame above


class MotionLibrary:
    """All clips of a motion file, on the GPU.

    Body and root trajectories are kept in float32. Joint angles are kept in `joint_dtype` on the GPU (float16 by
    default, which halves the memory of large datasets at an error below 0.002 rad) and in float32 on the host,
    from where episode starts are read.

    Args:
        path: motion file.
        device: torch device of the query tables.
        joint_names: joint order of the model. The stored joint angles are reordered to it.
        joint_dtype: dtype of the joint angles on the GPU.
    """

    def __init__(self, path: str, device: str | torch.device, joint_names: list[str],
                 joint_dtype: torch.dtype = torch.float16):
        data = np.load(path)
        self.device = torch.device(device)
        self.fps = float(data["fps"])
        self.clip_names = [str(x) for x in data["clip_names"]]
        self.n_clips = len(self.clip_names)
        self.body_names = [str(x) for x in data["body_names"]]
        stored = [str(x) for x in data["joint_names"]]
        assert sorted(stored) == sorted(joint_names), "the motion file and the model have different joints"
        order = [stored.index(name) for name in joint_names]

        # host copies (episode starts)
        self.clip_starts = data["clip_starts"].astype(np.int64)
        self.clip_frames = data["clip_frames"].astype(np.int64)
        self.clip_lengths = data["clip_lengths"].astype(np.float32)
        self.sample_weight = data["sample_weight"].astype(np.float64)
        self.keep_airborne = data["keep_airborne"].astype(bool)
        self.joint_pos = np.ascontiguousarray(data["joint_pos"][:, order].astype(np.float32))
        self.root_pos = data["root_pos"].astype(np.float32)
        self.root_quat = data["root_quat"].astype(np.float32)
        self.root_lin_vel = data["root_lin_vel"].astype(np.float32)
        self.terrain_boxes = data["terrain_boxes"].astype(np.float32) if "terrain_boxes" in data.files else None
        self.is_terrain = data["is_terrain"].astype(bool) if "is_terrain" in data.files else None

        # device copies (per-step queries)
        def gpu(x, dtype=torch.float32):
            return torch.from_numpy(np.ascontiguousarray(x)).to(dtype).to(self.device)

        self.body_pos_t = gpu(data["body_pos"])
        self.body_vel_t = gpu(data["body_vel"])
        self.joint_pos_t = gpu(self.joint_pos, joint_dtype)
        self.clip_lengths_t = gpu(self.clip_lengths)
        self.clip_frames_t = gpu(self.clip_frames, torch.int64)
        self.clip_starts_t = gpu(self.clip_starts, torch.int64)

    def position(self, clip: torch.Tensor, t: torch.Tensor) -> FramePosition:
        """Frames around clip time t [N] (seconds, clamped to the clip) of clips [N]."""
        length = self.clip_lengths_t[clip]
        n_frames = self.clip_frames_t[clip]
        t = torch.minimum(t.clamp(min=0.0), length - 1e-6)
        phase = t / torch.where(length > 0, length, torch.ones_like(length))
        x = phase.double() * (n_frames - 1).double()
        below = torch.minimum(x.floor().long(), n_frames - 1)
        above = torch.minimum(below + 1, n_frames - 1)
        weight = (x - below.double()).clamp(0.0, 1.0).float()
        start = self.clip_starts_t[clip]
        return FramePosition(below + start, above + start, weight)

    def position_host(self, clips: np.ndarray, times: np.ndarray) -> FramePosition:
        """`position` on the host, for numpy clips and times (episode starts)."""
        length = self.clip_lengths[clips]
        n_frames = self.clip_frames[clips]
        t = np.clip(times, 0.0, length - 1e-6)
        x = t / np.where(length > 0, length, 1.0) * (n_frames - 1)
        below = np.minimum(np.floor(x).astype(np.int64), n_frames - 1)
        above = np.minimum(below + 1, n_frames - 1)
        weight = np.clip(x - below, 0.0, 1.0).astype(np.float32)
        start = self.clip_starts[clips]
        return FramePosition(below + start, above + start, weight)

    @staticmethod
    def lerp(table: torch.Tensor, p: FramePosition) -> torch.Tensor:
        """Rows of `table` interpolated at frame positions p, in float32."""
        a = table[p.below].float()
        return a + (table[p.above].float() - a) * p.weight.reshape(-1, *([1] * (table.dim() - 1)))

    @staticmethod
    def nlerp(quats: torch.Tensor, p: FramePosition) -> torch.Tensor:
        """Quaternion rows [.., 4] interpolated on the same hemisphere and normalized."""
        q0, q1 = quats[p.below].float(), quats[p.above].float()
        q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
        q = q0 + (q1 - q0) * p.weight[:, None]
        return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)

    @staticmethod
    def lerp_host(table: np.ndarray, p: FramePosition) -> np.ndarray:
        """`lerp` on the host."""
        a = table[p.below].astype(np.float32)
        return a + (table[p.above].astype(np.float32) - a) * p.weight.reshape(-1, *([1] * (table.ndim - 1)))

    @staticmethod
    def nlerp_host(quats: np.ndarray, p: FramePosition) -> np.ndarray:
        """`nlerp` on the host."""
        q0, q1 = quats[p.below].astype(np.float32), quats[p.above].astype(np.float32)
        q1 = np.where((q0 * q1).sum(-1, keepdims=True) < 0, -q1, q1)
        q = q0 + (q1 - q0) * p.weight[:, None]
        return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
