"""Parallel MyoFullBody worlds that start inside reference clips and are driven by muscle excitations.

An episode starts at a random time of a random clip (reference state initialization): the body takes the
reference pose and velocities and the muscle activations of a precomputed static optimization for that frame, at
the reference height (raised only if a foot would be less than `sole_clearance` above the ground, as in every clip
that myodyssey.data writes: keep_airborne). It ends when the tracked bodies drift too far from the reference
(failure), or when the clip or the time limit runs out.

All worlds share the origin: they never interact, so no spatial offset between them is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from myodyssey.body import Kinematics
from myodyssey.body.model import FOOT_BODIES, SUBSTEPS, TRACKED_BODIES, scene_spec
from myodyssey.body.rotations import rotate_inverse
from myodyssey.env.motions import MotionLibrary
from myodyssey.env.simulator import Simulator
from myodyssey.env.terrain import add_box_slots, box_quat, box_table


def excitation(action: torch.Tensor) -> torch.Tensor:
    """Muscle excitation in [0, 1] of a policy action in [-1, 1]."""
    return 0.5 * action + 0.5


@dataclass
class EnvConfig:
    n_envs: int = 4096
    episode_seconds: float = 40.0
    start_margin: float = 1.0  # s, episodes start at least this long before the end of the clip
    spawn_height: float = 0.03  # m, the body is first placed this much above the reference
    sole_clearance: float = 0.005  # m, minimum height of the feet above the ground at the start
    velocity_difference: float = 1.0 / 30.0  # s, finite difference of the starting velocities
    max_start_spin: float = 2.0  # rad/s, cap of each component of the starting root angular velocity
    terrain_envs: int = 0  # the first worlds play the terrain clips of the motion file, the others the flat ones


class TrackingEnv:
    """MuJoCo Warp worlds that track clips of a motion file.

    Args:
        motions_path: motion file (see myodyssey.env.motions).
        spawn_path: starting activations of the clips (spawn_activations.npz).
        device: CUDA device.
        config: environment settings.
        termination_distance: an episode fails when the mean distance of the tracked bodies to the reference
            exceeds it (m).
        seed: seed of the episode starts.
    """

    def __init__(self, motions_path: str, spawn_path: str, device: str, config: EnvConfig | None = None,
                 termination_distance: float = 0.3, seed: int = 0):
        self.config = c = config or EnvConfig()
        self.device = torch.device(device)
        self.n_envs = c.n_envs
        self.termination_distance = termination_distance
        self.rng = np.random.default_rng(seed)
        boxes = box_table(np.load(motions_path))
        spec = scene_spec()
        if boxes is not None:  # one slot per box column, compiled at its largest size in the dataset
            add_box_slots(spec, boxes[:, :, 3:6].max(0))
        self.model = mj = spec.compile()
        self.sim = Simulator(mj, c.n_envs, device)
        self.dt = SUBSTEPS * float(mj.opt.timestep)
        self.max_steps = int(round(c.episode_seconds / self.dt))

        joints = [j for j in range(mj.njnt) if mj.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        self.joint_names = [mj.joint(j).name for j in joints]
        self.qpos_adr = torch.as_tensor([mj.jnt_qposadr[j] for j in joints], device=self.device)
        self.qvel_adr = torch.as_tensor([mj.jnt_dofadr[j] for j in joints], device=self.device)
        self.act_adr = torch.as_tensor(mj.actuator_actadr, device=self.device)
        self.tracked = torch.as_tensor([mj.body(b).id for b in TRACKED_BODIES], device=self.device)
        feet = {mj.body(b).id for b in FOOT_BODIES}
        soles = [g for g in range(mj.ngeom) if mj.geom_contype[g] and mj.geom_bodyid[g] in feet]
        self.sole_geoms = torch.as_tensor(soles, device=self.device)
        self.sole_type = torch.as_tensor(mj.geom_type[soles], device=self.device)
        self.sole_size = torch.as_tensor(mj.geom_size[soles], dtype=torch.float32, device=self.device)

        self.motions = MotionLibrary(motions_path, device, self.joint_names)
        spawn = np.load(spawn_path)
        assert [str(x) for x in spawn["muscle_names"]] == [mj.actuator(i).name for i in range(mj.nu)]
        self.spawn_act = spawn["activations"]
        self.spawn_row_start = spawn["row_start"].astype(np.int64)
        self.spawn_every = int(spawn["spawn_every"])
        self.pools = self._sampling_pools()
        self.boxes = None
        if boxes is not None:
            self.boxes = torch.as_tensor(boxes, device=self.device)
            self.box_geoms = [mj.geom(f"box_{k}").id for k in range(boxes.shape[1])]
            self.box_mocap = [int(mj.body_mocapid[mj.body(f"box_{k}").id]) for k in range(boxes.shape[1])]
            self.sim.expand_model_fields(("geom_size",))

        self.clip = torch.zeros(c.n_envs, dtype=torch.long, device=self.device)
        self.time = torch.zeros(c.n_envs, device=self.device)
        self.offset = torch.zeros(c.n_envs, 3, device=self.device)  # reference shift: only the start height
        self.episode_steps = torch.zeros(c.n_envs, dtype=torch.long, device=self.device)
        self.reset(torch.arange(c.n_envs, device=self.device))
        self.sim.forward()

    def body_state(self, kinematics: Kinematics) -> dict[str, torch.Tensor]:
        """State fields of every world (see myodyssey.learning.state)."""
        d = self.sim.data
        independent = kinematics.independent_cols
        return {
            "root_pos": d.qpos[:, 0:3], "root_quat": d.qpos[:, 3:7],
            "q": d.qpos[:, kinematics.qpos_adr[independent]],
            "root_lin_vel": d.qvel[:, 0:3], "root_ang_vel": d.qvel[:, 3:6],
            "qd": d.qvel[:, kinematics.qvel_adr[independent]],
            "act": d.act[:, self.act_adr],
        }

    # -- stepping -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the excitations of `action` for one control step; returns (failed, truncated), bool [N].

        Worlds that ended are reset before returning, so the state is always the start of a valid step.
        """
        d = self.sim.data
        d.ctrl[:] = excitation(action)
        for _ in range(SUBSTEPS):
            self.sim.step()
        self.time += self.dt
        self.episode_steps += 1
        # After mj_step the body frames in the data still belong to the start of the last substep. The episode
        # end test uses them, as the environment of the paper's training did.
        broken = d.qpos.isnan().any(-1) | d.qvel.isnan().any(-1) | d.act.isnan().any(-1)
        failed = broken | (self.deviation() > self.termination_distance)
        truncated = (self.time > self.motions.clip_lengths_t[self.clip]) | (self.episode_steps >= self.max_steps)
        done = (failed | truncated).nonzero().squeeze(-1)
        if len(done):
            self.reset(done)
        self.sim.forward()
        return failed, truncated & ~failed

    def deviation(self) -> torch.Tensor:
        """Mean distance [N] of the tracked bodies to the reference at the current clip time (m, world frame)."""
        ref = self.motions.lerp(self.motions.body_pos_t, self.motions.position(self.clip, self.time))
        return (self.sim.data.xpos[:, self.tracked] - (ref + self.offset[:, None])).norm(dim=-1).mean(-1)

    # -- episode starts -----------------------------------------------------------------------------------------
    def _sampling_pools(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """(clips, probabilities, worlds) of each pool: terrain clips for the first `terrain_envs` worlds and flat
        clips for the others, or every clip for every world. Probabilities follow the clips' sample weights."""
        motions, n = self.motions, self.n_envs
        groups = [(np.arange(motions.n_clips), np.ones(n, dtype=bool))]
        if self.config.terrain_envs > 0:
            assert motions.is_terrain is not None, "terrain_envs needs a motion file with is_terrain"
            terrain = np.arange(n) < self.config.terrain_envs
            groups = [(np.nonzero(motions.is_terrain)[0], terrain), (np.nonzero(~motions.is_terrain)[0], ~terrain)]
        pools = []
        for clips, worlds in groups:
            if worlds.any():
                assert len(clips), "a group of worlds has no clips to play"
                weight = motions.sample_weight[clips]
                pools.append((clips, weight / weight.sum(), worlds))
        return pools

    def sample_starts(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Random clips of each world's pool and random start times on the spawn grid, for worlds `ids`."""
        clips = np.empty(len(ids), dtype=np.int64)
        for pool, probability, worlds in self.pools:
            pick = worlds[ids]
            clips[pick] = self.rng.choice(pool, size=int(pick.sum()), p=probability)
        lengths = self.motions.clip_lengths[clips]
        times = self.rng.uniform(0.0, np.maximum(lengths - self.config.start_margin, 0.0)).astype(np.float32)
        return clips, self.snap_to_spawn_grid(clips, times)

    def snap_to_spawn_grid(self, clips: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Start times moved down to the nearest frame with a precomputed activation (every spawn_every-th)."""
        x, n_frames, length = self._grid_position(clips, times)
        j = np.floor(x / self.spawn_every + 1e-6)
        return (j * self.spawn_every * length / np.maximum(n_frames - 1, 1)).astype(np.float32)

    @torch.no_grad()
    def reset(self, ids: torch.Tensor, clips: np.ndarray | None = None, times: np.ndarray | None = None) -> None:
        """Start new episodes in worlds `ids`, at random starts unless `clips` and `times` (on the spawn grid) are
        given. The caller runs a forward pass afterwards (step() does)."""
        self.sim.reset(ids)
        if clips is None:
            clips, times = self.sample_starts(ids.cpu().numpy())
        pos, quat = self._set_start_state(ids, clips, times)
        lift = self._place_on_ground(ids, clips, pos, quat)
        self.clip[ids] = torch.as_tensor(clips, device=self.device)
        self.time[ids] = torch.as_tensor(times, device=self.device)
        self.offset[ids] = 0.0
        self.offset[ids, 2] = self._tensor(self.config.spawn_height + lift)
        self.episode_steps[ids] = 0
        if self.boxes is not None:
            self._place_boxes(ids)

    def _set_start_state(self, ids: torch.Tensor, clips: np.ndarray, times: np.ndarray):
        """Reference pose, velocities and starting activations, with the body `spawn_height` above the reference.
        Returns the root position and orientation (host arrays)."""
        c, motions, d = self.config, self.motions, self.sim.data
        frame = motions.position_host(clips, times)
        frame_next = motions.position_host(clips, times + c.velocity_difference)
        root_pos = motions.lerp_host(motions.root_pos, frame)
        pos = np.stack([root_pos[:, 0], root_pos[:, 1], root_pos[:, 2] + c.spawn_height], -1).astype(np.float32)
        quat_now = motions.nlerp_host(motions.root_quat, frame)
        quat = _normalized(quat_now)
        spin = _angular_velocity(quat_now, motions.nlerp_host(motions.root_quat, frame_next), c.velocity_difference)
        spin = np.clip(spin, -c.max_start_spin, c.max_start_spin)
        quat_t = self._tensor(quat)
        d.qpos[ids, 0:7] = torch.cat([self._tensor(pos), quat_t], -1)
        d.qvel[ids, 0:3] = self._tensor(motions.lerp_host(motions.root_lin_vel, frame))
        d.qvel[ids, 3:6] = rotate_inverse(quat_t, self._tensor(spin))  # the free joint takes it in the body frame
        q = motions.lerp_host(motions.joint_pos, frame)
        qd = (motions.lerp_host(motions.joint_pos, frame_next) - q) / c.velocity_difference
        d.qpos[ids[:, None], self.qpos_adr] = self._tensor(q)
        d.qvel[ids[:, None], self.qvel_adr] = self._tensor(qd)
        d.act[ids[:, None], self.act_adr] = self._tensor(self.spawn_act[self._spawn_rows(clips, times)])
        return pos, quat

    def _place_on_ground(self, ids: torch.Tensor, clips: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """Move the bodies vertically so that the lowest foot point is `sole_clearance` above the floor, or, in clips
        that may start in flight, at the reference height if the feet are higher. Returns the vertical shift."""
        c = self.config
        self.sim.kinematics()
        sole = self._lowest_sole(ids)
        keep_airborne = torch.as_tensor(self.motions.keep_airborne[clips], device=self.device)
        clearance = torch.where(keep_airborne, torch.clamp(sole - c.spawn_height, min=c.sole_clearance),
                                torch.full_like(sole, c.sole_clearance))
        lift = (clearance - sole).cpu().numpy()
        pos[:, 2] = pos[:, 2] + lift
        self.sim.data.qpos[ids, 0:7] = torch.cat([self._tensor(pos), self._tensor(quat)], -1)
        return lift.astype(np.float32)

    def _place_boxes(self, ids: torch.Tensor) -> None:
        """Move the box slots of worlds `ids` to the boxes of their clips."""
        d, model = self.sim.data, self.sim.model
        boxes = self.boxes[self.clip[ids]]  # [M, K, 8]
        quat = box_quat(boxes[..., 6], boxes[..., 7])
        for k, (geom, mocap) in enumerate(zip(self.box_geoms, self.box_mocap)):
            d.mocap_pos[ids, mocap] = boxes[:, k, 0:3]
            d.mocap_quat[ids, mocap] = quat[:, k]
            model.geom_size[ids, geom] = boxes[:, k, 3:6]

    # -- helpers ------------------------------------------------------------------------------------------------
    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)

    def _grid_position(self, clips: np.ndarray, times: np.ndarray):
        length = self.motions.clip_lengths[clips].astype(np.float64)
        n_frames = self.motions.clip_frames[clips]
        return np.clip(times, 0.0, None) / np.where(length > 0, length, 1.0) * (n_frames - 1), n_frames, length

    def _spawn_rows(self, clips: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Rows of the starting-activation table of start times on the spawn grid."""
        x, n_frames, _ = self._grid_position(clips, times)
        s = self.spawn_every
        return self.spawn_row_start[clips] + np.minimum(np.rint(x / s).astype(np.int64), (n_frames - 1) // s)

    def _lowest_sole(self, ids: torch.Tensor) -> torch.Tensor:
        """Lowest point of the foot collision geoms (capsules, ellipsoids, boxes or spheres) in worlds `ids`."""
        d = self.sim.data
        z = d.geom_xpos[ids][:, self.sole_geoms, 2]
        row = d.geom_xmat[ids][:, self.sole_geoms, 2, :]  # world z of the geom axes
        size = self.sole_size
        capsule = z - row[..., 2].abs() * size[..., 1] - size[..., 0]
        ellipsoid = z - ((row * size) ** 2).sum(-1).sqrt()
        box = z - (row.abs() * size).sum(-1)
        sphere = z - size[..., 0]
        kind = self.sole_type
        lowest = torch.where(kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE), capsule,
                             torch.where(kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID), ellipsoid,
                                         torch.where(kind == int(mujoco.mjtGeom.mjGEOM_BOX), box, sphere)))
        return lowest.min(dim=1).values


def _normalized(q: np.ndarray) -> np.ndarray:
    """Unit wxyz quaternions (normalized in double precision, as scipy does)."""
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)


def _angular_velocity(q0: np.ndarray, q1: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity that turns the wxyz quaternions q0 into q1 in time dt."""
    r0 = Rotation.from_quat(q0[:, [1, 2, 3, 0]])
    r1 = Rotation.from_quat(q1[:, [1, 2, 3, 0]])
    return ((r1 * r0.inv()).as_rotvec() / dt).astype(np.float32)
