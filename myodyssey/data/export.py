"""Motion exports of mocap-to-myofullbody, the input of the training data.

`mocap2myo export motion <folder>` (with sources/mocap2myo.env: 50 Hz) writes a folder with

    motion_<name>_<fps>hz.npz         the clips back to back at one frame rate: clip_file (clip names), motion_fps,
                                      motion_num_frames, length_starts, root_pos, root_quat (wxyz), root_vel, gts and
                                      gvs (positions and velocities of the tracked bodies), tracked_bodies
    initial_poses_<name>_<fps>hz.npz  joint_names and qpos_joints, the joint angles of every frame
    index.json                        {"clips": [...]}: one row per clip in the order of the motion file, with the
                                      clip name ("file") and the recorded person ("subject"); the clips that failed
                                      the export's quality checks are not in the export
    scenes.json                       optional, the boxes of the clips on terrain in clip coordinates (meters,
                                      radians): {"clips": {name: {"boxes": [{"pos": [x, y, z], "size": [half sizes],
                                      "yaw": .., "pitch": ..}]}}}

The export holds every joint of the retargeting model, fingers included. The training body has none of the finger
joints, so its joints are taken from the export by name.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from myodyssey.body.model import TRACKED_BODIES

# dataset array -> (export file, export array) of the per-frame arrays
FRAME_ARRAYS = {
    "joint_pos": ("poses", "qpos_joints"),
    "root_pos": ("motion", "root_pos"),
    "root_quat": ("motion", "root_quat"),
    "root_lin_vel": ("motion", "root_vel"),
    "body_pos": ("motion", "gts"),
    "body_vel": ("motion", "gvs"),
}


class Export:
    """One export folder: the per-clip tables in memory, the per-frame arrays read on demand.

    Args:
        folder: the export folder.
        joint_names: joints of the training body, in its order.

    Attributes:
        fps: frame rate of every clip.
        clip_names: [C] clip names.
        clip_frames: [C] number of frames of each clip.
        clip_starts: [C] first frame of each clip.
        subjects: [C] subject of each clip, as the export names it.
        boxes: C arrays [K, 8] of terrain boxes (x, y, z, half sizes, yaw, pitch), empty for clips on flat ground.
    """

    def __init__(self, folder: str, joint_names: list[str]):
        self.folder = folder
        self.files = {}
        for kind, prefix in (("motion", "motion_"), ("poses", "initial_poses_")):
            found = glob.glob(os.path.join(folder, f"{prefix}*hz.npz"))
            assert len(found) == 1, f"{folder}: expected one {prefix}*hz.npz, found {len(found)}"
            self.files[kind] = found[0]
        motion = np.load(self.files["motion"])
        tracked = [str(x) for x in motion["tracked_bodies"]]
        assert tuple(tracked) == TRACKED_BODIES, f"{folder}: tracked bodies {tracked}"
        fps = np.unique(motion["motion_fps"])
        assert len(fps) == 1, f"{folder}: clips with different frame rates {fps}"
        self.fps = float(fps[0])
        self.clip_names = [str(x) for x in motion["clip_file"]]
        self.clip_frames = motion["motion_num_frames"].astype(np.int64)
        self.clip_starts = np.r_[0, np.cumsum(self.clip_frames)[:-1]].astype(np.int64)
        assert np.array_equal(motion["length_starts"], self.clip_starts), f"{folder}: clips must be contiguous"

        exported = [str(x) for x in np.load(self.files["poses"])["joint_names"]]
        missing = [name for name in joint_names if name not in exported]
        if missing:
            raise ValueError(f"{folder}: the export lacks joints of the training body: {missing}")
        self.joint_columns = np.array([exported.index(name) for name in joint_names])

        with open(os.path.join(folder, "index.json")) as f:
            rows = json.load(f)["clips"]
        assert len(rows) == len(self.clip_names), f"{folder}: index.json and the motion file differ in clips"
        for row, name in zip(rows, self.clip_names):
            assert row["file"] == name, f"{folder}: index.json lists {row['file']} where the motion file has {name}"
        self.subjects = np.array([str(row["subject"]) for row in rows])

        scenes = {}
        scene_file = os.path.join(folder, "scenes.json")
        if os.path.exists(scene_file):
            with open(scene_file) as f:
                scenes = json.load(f)["clips"]
        unknown = set(scenes) - set(self.clip_names)
        assert not unknown, f"{folder}: scenes.json has clips the motion file lacks: {sorted(unknown)[:5]}"
        self.boxes = [_boxes(scenes.get(name, {}).get("boxes", [])) for name in self.clip_names]

    def read(self, key: str, clips: np.ndarray) -> np.ndarray:
        """The frames of `clips` (indices, in this order) of one per-frame dataset array (FRAME_ARRAYS), float32."""
        kind, name = FRAME_ARRAYS[key]
        array = np.load(self.files[kind])[name]
        frames = np.concatenate([np.arange(self.clip_starts[c], self.clip_starts[c] + self.clip_frames[c])
                                 for c in clips])
        if key == "joint_pos":
            return array[frames[:, None], self.joint_columns[None]].astype(np.float32, copy=False)
        return array[frames].astype(np.float32, copy=False)


def _boxes(boxes: list[dict]) -> np.ndarray:
    """[K, 8] boxes in float32, the precision of the motion file, so that the static optimization sees the
    terrain the simulator will have."""
    return np.array([[*b["pos"], *b["size"], b["yaw"], b["pitch"]] for b in boxes], dtype=np.float32).reshape(-1, 8)
