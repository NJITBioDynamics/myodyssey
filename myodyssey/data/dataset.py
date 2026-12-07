"""Training datasets: a folder with motions.npz (the reference clips, myodyssey.env.motions) and
spawn_activations.npz (the starting muscle activations of every clip once per second, by static optimization),
made from motion exports of mocap-to-myofullbody (scripts/prepare_dataset.py) or by mixing prepared datasets
(scripts/mix_datasets.py). The files are written one array at a time, so that datasets of hundreds of hours fit in
memory.
"""

from __future__ import annotations

import itertools
import multiprocessing
import os
import zipfile

import numpy as np

from myodyssey.body.model import TRACKED_BODIES, body_spec
from myodyssey.data.export import FRAME_ARRAYS, Export
from myodyssey.data.mirror import MAX_CHECK_ERROR, MirrorMap
from myodyssey.data.splits import in_split
from myodyssey.data.static_optimization import StaticOptimization
from myodyssey.env.terrain import PARK_HALF, PARK_Z

MOTIONS, SPAWN = "motions.npz", "spawn_activations.npz"
MIRROR_SUFFIX = "__mirror"  # name of a clip's mirror image: <clip>__mirror
_CHECK_FRAMES = 300  # random frames of the mirrored datasets on which the mirror is checked
_CLIPS_PER_BATCH = 2000  # clips whose starting activations are solved at a time (memory)


def body_joints() -> list[str]:
    """The joints of the training body (without the root), in its order."""
    m = body_spec().compile()
    return [m.joint(j).name for j in range(1, m.njnt)]


# -- datasets from exports --------------------------------------------------------------------------------------
def select(export: Export, split_file: str | None = None, sources: list[str] = (),
           split: str | None = None) -> np.ndarray:
    """The clips of an export that belong to one split (myodyssey.data.splits).

    Args:
        export: the motion export.
        split_file: the split file (with `split`).
        sources: its data sources the export's subjects belong to (with `split`).
        split: the split; None keeps every clip.

    Returns:
        Indices of the clips, in the export's order.
    """
    if split is None:
        return np.arange(len(export.clip_names))
    return np.flatnonzero(in_split(export.subjects, split_file, list(sources), split))


def write_motions(folder: str, exports: list[Export], clips: list[np.ndarray]) -> None:
    """Write the motion file of a dataset.

    Every clip is sampled in proportion to its frames, so that an episode starts at a uniformly drawn frame of the
    dataset, and may start in flight.

    Args:
        folder: the dataset folder (created).
        exports: the motion exports.
        clips: per export the indices of its clips, in this order.
    """
    assert any(len(cs) for cs in clips), "no clip selected"
    exports, clips = zip(*[(e, cs) for e, cs in zip(exports, clips) if len(cs)])  # the others are not read
    assert len({e.fps for e in exports}) == 1, "the exports have different frame rates"
    names = [e.clip_names[c] for e, cs in zip(exports, clips) for c in cs]
    assert len(set(names)) == len(names), "clip names repeat across the exports"
    frames = np.concatenate([e.clip_frames[cs] for e, cs in zip(exports, clips)])
    boxes = [e.boxes[c] for e, cs in zip(exports, clips) for c in cs]
    fps = exports[0].fps
    tables = dict(
        fps=np.float32(fps), clip_names=np.array(names), clip_frames=frames,
        clip_lengths=((frames - 1) / fps).astype(np.float32),
        sample_weight=(frames / frames.sum()).astype(np.float32),
        keep_airborne=np.ones(len(frames), dtype=bool),
        joint_names=np.array(body_joints()), body_names=np.array(TRACKED_BODIES), **_terrain_tables(boxes))

    def frame_arrays():
        for key in FRAME_ARRAYS:
            blocks = [e.read(key, cs) for e, cs in zip(exports, clips)]
            yield key, blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
            del blocks

    os.makedirs(folder, exist_ok=True)
    _save_npz(os.path.join(folder, MOTIONS), _with_starts(tables), frame_arrays())


def _terrain_tables(boxes: list[np.ndarray]) -> dict:
    """terrain_boxes [C, K, 8] (unused slots parked) and is_terrain [C] of the clips' boxes; none without boxes."""
    slots = max(len(b) for b in boxes)
    if not slots:
        return {}
    table = np.zeros((len(boxes), slots, 8), np.float32)
    table[:, :, 2] = PARK_Z
    table[:, :, 3:6] = PARK_HALF
    for k, b in enumerate(boxes):
        table[k, :len(b)] = b
    return dict(terrain_boxes=table, is_terrain=np.array([len(b) > 0 for b in boxes]))


def _with_starts(tables: dict) -> dict:
    frames = tables["clip_frames"]
    return dict(tables, clip_starts=np.r_[0, np.cumsum(frames)[:-1]].astype(np.int64))


def _save_npz(path: str, tables: dict, arrays) -> None:
    """np.savez of the arrays of `tables` and of the (name, array) pairs that `arrays` yields one at a time."""
    with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, array in itertools.chain(tables.items(), arrays):
            with archive.open(name + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(array), allow_pickle=False)
            del array  # before the next array is made
    os.replace(path + ".part", path)


# -- starting activations ---------------------------------------------------------------------------------------
def spawn_activations(folder: str, workers: int = 8, every_seconds: float = 1.0) -> None:
    """Write the starting activations of every clip of a dataset, by static optimization.

    Args:
        folder: the dataset folder, with its motion file.
        workers: parallel processes.
        every_seconds: the time between solved frames of a clip (frames 0, s, 2 s, ...).
    """
    motions = np.load(os.path.join(folder, MOTIONS))
    fps = float(motions["fps"])
    every = max(1, int(round(every_seconds * fps)))
    starts, frames = motions["clip_starts"], motions["clip_frames"]
    qpos = np.concatenate([motions["root_pos"], motions["root_quat"], motions["joint_pos"]], 1)
    assert [str(x) for x in motions["joint_names"]] == body_joints(), "joints not in the order of the body model"
    boxes = motions["terrain_boxes"] if "terrain_boxes" in motions.files else np.zeros((len(frames), 0, 8))
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process (inherited at its start)
    results = []
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for first in range(0, len(frames), _CLIPS_PER_BATCH):
            batch = range(first, min(first + _CLIPS_PER_BATCH, len(frames)))
            jobs = [(fps, every, qpos[starts[k]:starts[k] + frames[k]].astype(np.float64),
                     boxes[k][boxes[k][:, 2] != PARK_Z].astype(np.float64)) for k in batch]
            results += pool.map(_solve_clip, jobs, chunksize=1)
    rows = np.array([len(a) for a, _ in results])
    model = body_spec().compile()
    np.savez(os.path.join(folder, SPAWN), activations=np.concatenate([a for a, _ in results]).astype(np.float16),
             residual=np.concatenate([r for _, r in results]), row_start=np.r_[0, np.cumsum(rows)[:-1]],
             spawn_every=np.int64(every), muscle_names=np.array([model.actuator(i).name for i in range(model.nu)]))


_SOLVER = None  # one per worker process


def _solve_clip(job):
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = StaticOptimization(body_spec().compile())
    fps, every, qpos, boxes = job
    return _SOLVER.clip(qpos, fps, np.arange(0, len(qpos), every), boxes)


# -- mixing datasets --------------------------------------------------------------------------------------------
def mix(out: str, folders: list[str], mirrored: list[str] = ()) -> None:
    """Join prepared datasets into one, optionally with the mirror images of some of them.

    The clips follow in the order of the datasets, then the mirror images (myodyssey.data.mirror; named
    <clip>__mirror) in the same order; a mirror image's starting activations are its clip's with the muscles of the
    two sides exchanged. The environment samples the terrain clips and the flat clips as two pools, in the worlds that
    EnvConfig.terrain_envs gives to each (training requires it for a mix of both), within each pool in proportion to
    the sample weights. As in the paper's terrain stage, flat clips are weighted by their frames and terrain clips by
    their duration.

    Args:
        out: the folder of the mixed dataset (created).
        folders: the prepared datasets.
        mirrored: those of `folders` whose mirror images are added.
    """
    assert set(mirrored) <= set(folders), "the mirrored datasets must be among the mixed ones"
    parts = [np.load(os.path.join(f, MOTIONS)) for f in folders]
    spawns = [np.load(os.path.join(f, SPAWN)) for f in folders]
    flipped = [folders.index(f) for f in folders if f in mirrored]
    first = parts[0]
    for key in ("fps", "joint_names", "body_names"):
        assert all(np.array_equal(p[key], first[key]) for p in parts), f"the datasets differ in {key}"
    for key in ("muscle_names", "spawn_every"):
        assert all(np.array_equal(s[key], spawns[0][key]) for s in spawns), f"the datasets differ in {key}"
    order = [*range(len(parts)), *flipped]  # dataset of each block of clips
    is_mirror = [False] * len(parts) + [True] * len(flipped)
    joint_names, body_names = [str(x) for x in first["joint_names"]], [str(x) for x in first["body_names"]]
    mirror = MirrorMap(body_spec().compile(), joint_names) if flipped else None
    if mirror is not None:
        _check_mirror(mirror, [parts[i] for i in flipped])
    body_order = MirrorMap.body_order(body_names)

    names = np.concatenate([[str(x) + (MIRROR_SUFFIX if m else "") for x in parts[i]["clip_names"]]
                            for i, m in zip(order, is_mirror)])
    assert len(set(names)) == len(names), "clip names repeat across the datasets"
    frames = np.concatenate([parts[i]["clip_frames"] for i in order]).astype(np.int64)
    lengths = np.concatenate([parts[i]["clip_lengths"] for i in order]).astype(np.float32)
    terrain = _terrain_tables([b for i, m in zip(order, is_mirror) for b in _clip_boxes(parts[i], m)])
    is_terrain = terrain.get("is_terrain", np.zeros(len(frames), dtype=bool))
    weight = lengths.copy()  # terrain clips: their duration
    flat = ~is_terrain
    weight[flat] = (frames[flat] / frames[flat].sum()).astype(np.float32)  # flat clips: fraction of the flat frames
    tables = dict(
        fps=first["fps"], clip_names=names, clip_frames=frames, clip_lengths=lengths, sample_weight=weight,
        keep_airborne=np.concatenate([parts[i]["keep_airborne"] for i in order]),
        joint_names=first["joint_names"], body_names=first["body_names"], **terrain)

    def frame_arrays():
        for key in FRAME_ARRAYS:
            blocks = [parts[i][key] for i in range(len(parts))]
            for i in flipped:
                x = blocks[i]
                if key == "joint_pos":
                    blocks.append(mirror.joints(x))
                elif key == "root_quat":
                    blocks.append(mirror.root_quat(x).astype(np.float32))
                elif key in ("body_pos", "body_vel"):
                    blocks.append(MirrorMap.vectors(x)[:, body_order])
                else:
                    blocks.append(MirrorMap.vectors(x))
            yield key, np.concatenate(blocks)
            del blocks

    os.makedirs(out, exist_ok=True)
    _save_npz(os.path.join(out, MOTIONS), _with_starts(tables), frame_arrays())

    muscle_order = MirrorMap.muscle_order([str(x) for x in spawns[0]["muscle_names"]])
    every = int(spawns[0]["spawn_every"])
    activations, residuals, counts = [], [], []
    for i, m in zip(order, is_mirror):
        rows = _spawn_rows(spawns[i], parts[i]["clip_frames"], every)
        a = spawns[i]["activations"][rows]
        activations.append(a[:, muscle_order] if m else a)
        residuals.append(spawns[i]["residual"][rows])
        counts.append((parts[i]["clip_frames"] - 1) // every + 1)
    counts = np.concatenate(counts)
    np.savez(os.path.join(out, SPAWN), activations=np.concatenate(activations),
             residual=np.concatenate(residuals), row_start=np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64),
             spawn_every=spawns[0]["spawn_every"], muscle_names=spawns[0]["muscle_names"])


def _clip_boxes(motions, mirrored: bool) -> list[np.ndarray]:
    """The boxes [K, 8] of each clip of a dataset (none without terrain), mirrored if asked."""
    if "terrain_boxes" not in motions.files:
        return [np.zeros((0, 8), np.float32)] * len(motions["clip_frames"])
    boxes = [b[b[:, 2] != PARK_Z] for b in motions["terrain_boxes"]]
    return [MirrorMap.boxes(b) for b in boxes] if mirrored else boxes


def _spawn_rows(spawn, frames: np.ndarray, every: int) -> np.ndarray:
    """Rows of the starting-activation table of every clip, in clip order."""
    starts = spawn["row_start"]
    return np.concatenate([starts[k] + np.arange((n - 1) // every + 1) for k, n in enumerate(frames)])


def _check_mirror(mirror: MirrorMap, parts: list) -> None:
    """Forward-kinematics check of the mirror on random frames of the datasets to be mirrored."""
    rng = np.random.default_rng(0)
    for p in parts:
        pick = np.sort(rng.choice(len(p["root_pos"]), min(_CHECK_FRAMES, len(p["root_pos"])), replace=False))
        error = mirror.check(p["root_pos"][pick].astype(np.float64), p["root_quat"][pick].astype(np.float64),
                             p["joint_pos"][pick].astype(np.float64))
        assert error < MAX_CHECK_ERROR, f"the mirrored poses are off by {1e3 * error:.1f} mm"
