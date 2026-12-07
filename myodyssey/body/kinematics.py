"""Joint coupling and forward kinematics of a body in a compiled MuJoCo model, as torch functions.

The body is described by its independent joints. Every other joint of the model is either coupled to one
independent joint by a polynomial joint equality (lumbar, shoulder girdle, knee) or locked to a constant
(two abdominal joints). Forward kinematics follows mj_kinematics and also returns body twists, so that the velocity of
every center of mass is available without a Jacobian. All results match MuJoCo to float32 precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np
import torch

from myodyssey.body.rotations import matmul, matvec, quat_to_mat


@dataclass
class _DepthLevel:
    """Bodies at one depth of the kinematic tree. Their parents are all in the previous level."""

    start: int  # position of the first body of this level in the depth-sorted body order
    parent: torch.Tensor  # [n] index of each parent within the previous level
    offset_pos: torch.Tensor  # [n, 3] body position in the parent frame
    offset_mat: torch.Tensor  # [n, 3, 3] body orientation in the parent frame
    joint_col: torch.Tensor  # [n, J] column of each joint in the padded joint vector
    is_slide: torch.Tensor  # [n, J] slide joint (otherwise hinge)
    axis: torch.Tensor  # [n, J, 3] joint axis in the body frame
    anchor: torch.Tensor  # [n, J, 3] joint anchor in the body frame
    skew: torch.Tensor  # [n, J, 3, 3] cross-product matrix of the axis
    skew2: torch.Tensor  # [n, J, 3, 3] its square
    eye: torch.Tensor  # [3, 3]


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
    return m.reshape(3, 3)


def _skew_np(a: np.ndarray) -> np.ndarray:
    x, y, z = a
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class Kinematics:
    """Joint coupling and forward kinematics of the free-floating body of a compiled model.

    Args:
        model: compiled MuJoCo model that contains the body (and possibly a floor and fixed or mocap objects).
        device: torch device of all tensors.
        prefix: name prefix of the body's elements in the model, removed from the names.
        keep_bodies: body names (without prefix) that forward kinematics must return. Only these bodies and
            their ancestors are kept. None keeps every body.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        device: str | torch.device,
        prefix: str = "",
        keep_bodies: Iterable[str] | None = None,
    ):
        self.device = torch.device(device)
        f32 = dict(dtype=torch.float32, device=self.device)
        m = model
        names = [m.body(i).name for i in range(m.nbody)]
        free_joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free_joints) == 1, "the model must contain exactly one free-floating body"
        free = free_joints[0]
        root = int(m.jnt_bodyid[free])
        assert m.body_jntnum[root] == 1
        bodies = [b for b in range(m.nbody) if m.body_rootid[b] == root]

        # Hinge and slide joints of the body, in qpos order, one degree of freedom each.
        joints = sorted((j for j in range(m.njnt) if m.jnt_bodyid[j] in bodies and j != free),
                        key=lambda j: m.jnt_qposadr[j])
        for j in joints:
            assert m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        column = {j: k for k, j in enumerate(joints)}
        self.joint_names = [m.joint(j).name.removeprefix(prefix) for j in joints]
        self.n_joints = len(joints)
        self.qpos_adr = torch.as_tensor([m.jnt_qposadr[j] for j in joints], device=self.device)
        self.qvel_adr = torch.as_tensor([m.jnt_dofadr[j] for j in joints], device=self.device)
        self.qpos0 = torch.as_tensor(np.array([m.qpos0[m.jnt_qposadr[j]] for j in joints]), **f32)
        limited = np.array([bool(m.jnt_limited[j]) for j in joints])
        self.q_low = torch.as_tensor(np.where(limited, [m.jnt_range[j, 0] for j in joints], -np.inf), **f32)
        self.q_high = torch.as_tensor(np.where(limited, [m.jnt_range[j, 1] for j in joints], np.inf), **f32)

        self._init_coupling(m, column)
        self._init_tree(m, names, bodies, root, column, prefix, keep_bodies)

    def _init_coupling(self, m: mujoco.MjModel, column: dict[int, int]) -> None:
        """Joint equalities: dependent joint = polynomial of one independent joint, or a constant."""
        f32 = dict(dtype=torch.float32, device=self.device)
        dependent, source, coefficients = [], [], []
        for e in range(m.neq):
            if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or not m.eq_active0[e]:
                continue
            j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            if j1 not in column:
                continue
            dependent.append(column[j1])
            source.append(column[j2] if j2 >= 0 else -1)
            coefficients.append(m.eq_data[e, :5].copy())
        assert len(set(dependent)) == len(dependent), "a joint has two equalities"
        assert all(s == -1 or s not in set(dependent) for s in source), "chained joint equality"

        independent = [k for k in range(self.n_joints) if k not in set(dependent)]
        position = {k: i for i, k in enumerate(independent)}
        self.independent_cols = torch.as_tensor(independent, device=self.device)
        self.independent_names = [self.joint_names[k] for k in independent]
        self.n_independent = len(independent)
        self.dependent_cols = torch.as_tensor(dependent, device=self.device)
        self.dependent_source = torch.as_tensor([position[s] if s >= 0 else 0 for s in source], device=self.device)
        self.dependent_has_source = torch.as_tensor([s >= 0 for s in source], device=self.device)
        self.dependent_coef = torch.as_tensor(np.array(coefficients), **f32)  # [n_dependent, 5]
        self.dependent_y0 = self.qpos0[self.dependent_cols]
        self.dependent_x0 = torch.where(self.dependent_has_source,
                                        self.qpos0[self.independent_cols][self.dependent_source],
                                        torch.zeros_like(self.dependent_y0))
        cols = torch.cat([self.independent_cols, self.dependent_cols])
        self._unpermute = torch.empty_like(cols)
        self._unpermute[cols] = torch.arange(len(cols), device=self.device)

    def _init_tree(self, m, names, bodies, root, column, prefix, keep_bodies) -> None:
        """Bodies sorted by depth, grouped into levels whose parents all lie in the previous level."""
        f32 = dict(dtype=torch.float32, device=self.device)
        if keep_bodies is not None:
            needed = set()
            for name in keep_bodies:
                b = names.index(prefix + name)
                while b in bodies and b not in needed:
                    needed.add(b)
                    b = int(m.body_parentid[b])
            bodies = [b for b in bodies if b in needed]
        depth = {root: 0}
        for b in bodies:  # MuJoCo orders every parent before its children
            if b != root:
                depth[b] = depth[m.body_parentid[b]] + 1
        order = sorted(bodies, key=lambda b: (depth[b], b))
        position = {b: k for k, b in enumerate(order)}
        self.body_names = [names[b].removeprefix(prefix) for b in order]
        self.body_com = torch.as_tensor(np.stack([m.body_ipos[b] for b in order]), **f32)

        pad = self.n_joints  # the padded joint vector ends with a zero column
        self.levels: list[_DepthLevel] = []
        for d in range(1, max(depth.values()) + 1):
            level = [b for b in order if depth[b] == d]
            n, n_joint = len(level), max(1, max(int(m.body_jntnum[b]) for b in level))
            joint_col = np.full((n, n_joint), pad)
            is_slide = np.zeros((n, n_joint), bool)
            axis = np.zeros((n, n_joint, 3))
            axis[..., 2] = 1.0
            anchor = np.zeros((n, n_joint, 3))
            for i, b in enumerate(level):
                for s in range(int(m.body_jntnum[b])):
                    j = int(m.body_jntadr[b]) + s
                    assert j in column, (names[b], m.joint(j).name)
                    joint_col[i, s] = column[j]
                    is_slide[i, s] = m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
                    axis[i, s] = m.jnt_axis[j]
                    anchor[i, s] = m.jnt_pos[j]
            skew = np.array([[_skew_np(a) for a in row] for row in axis])
            previous_start = self.levels[-1].start if self.levels else 0
            start = position[level[0]]
            assert [position[b] for b in level] == list(range(start, start + n))
            self.levels.append(_DepthLevel(
                start=start,
                parent=torch.as_tensor([position[m.body_parentid[b]] - previous_start for b in level],
                                       device=self.device),
                offset_pos=torch.as_tensor(np.stack([m.body_pos[b] for b in level]), **f32),
                offset_mat=torch.as_tensor(np.stack([_quat_to_mat_np(m.body_quat[b]) for b in level]), **f32),
                joint_col=torch.as_tensor(joint_col, device=self.device),
                is_slide=torch.as_tensor(is_slide, device=self.device),
                axis=torch.as_tensor(axis, **f32),
                anchor=torch.as_tensor(anchor, **f32),
                skew=torch.as_tensor(skew, **f32),
                skew2=torch.as_tensor(skew @ skew, **f32),
                eye=torch.eye(3, **f32),
            ))

    # -- names to indices ------------------------------------------------------------------------------

    def body_index(self, names: Iterable[str]) -> torch.Tensor:
        """Positions of the named bodies in the output of `forward`."""
        return torch.as_tensor([self.body_names.index(n) for n in names], device=self.device)

    def joint_index(self, names: Iterable[str]) -> torch.Tensor:
        """Columns of the named joints in the full joint vector."""
        return torch.as_tensor([self.joint_names.index(n) for n in names], device=self.device)

    # -- joint coupling --------------------------------------------------------------------------------

    def _coupling(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dependent joint angles and their derivatives with respect to their source joints."""
        x = q[:, self.dependent_source] - self.dependent_x0
        x = torch.where(self.dependent_has_source, x, torch.zeros_like(x))
        c = self.dependent_coef
        y = self.dependent_y0 + c[:, 0] + x * (c[:, 1] + x * (c[:, 2] + x * (c[:, 3] + x * c[:, 4])))
        dy = c[:, 1] + x * (2 * c[:, 2] + x * (3 * c[:, 3] + x * 4 * c[:, 4]))
        dy = torch.where(self.dependent_has_source, dy, torch.zeros_like(dy))
        return y, dy

    def expand(self, q: torch.Tensor, qd: torch.Tensor | None = None):
        """Full joint angles (and velocities) [N, n_joints] from the independent ones [N, n_independent]."""
        y, dy = self._coupling(q)
        q_full = torch.cat([q, y], dim=1)[:, self._unpermute]
        if qd is None:
            return q_full
        qd_full = torch.cat([qd, dy * qd[:, self.dependent_source]], dim=1)[:, self._unpermute]
        return q_full, qd_full

    def coupling_jacobian(self, q: torch.Tensor) -> torch.Tensor:
        """Derivative of the full joint angles with respect to the independent ones [N, n_joints, n_independent]."""
        _, dy = self._coupling(q)
        jac = torch.zeros(q.shape[0], self.n_joints, self.n_independent, device=q.device)
        jac[:, self.independent_cols, torch.arange(self.n_independent, device=q.device)] = 1.0
        jac[:, self.dependent_cols, self.dependent_source] = dy
        return jac

    # -- forward kinematics ----------------------------------------------------------------------------

    def forward(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        q_full: torch.Tensor,
        root_lin_vel: torch.Tensor | None = None,
        root_ang_vel: torch.Tensor | None = None,
        qd_full: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Frames, and with velocities also twists, of every kept body in depth-sorted order.

        Args:
            root_pos: [N, 3] root position in the world frame.
            root_quat: [N, 4] root orientation, wxyz.
            q_full: [N, n_joints] all joint angles.
            root_lin_vel: [N, 3] root linear velocity in the world frame (free joint qvel[0:3]).
            root_ang_vel: [N, 3] root angular velocity in the root frame (free joint qvel[3:6]).
            qd_full: [N, n_joints] all joint velocities. Twists are computed only when given.

        Returns:
            xpos, xmat, xipos: body origins, orientations and centers of mass in the world frame.
            w, vo, vcom (with velocities): angular velocity, velocity of the body-fixed point at the world
            origin and linear velocity of the center of mass, all in the world frame.
        """
        with_vel = qd_full is not None
        zero = torch.zeros(q_full.shape[0], 1, device=q_full.device, dtype=q_full.dtype)
        q_pad = torch.cat([q_full - self.qpos0, zero], dim=1)
        root_mat = quat_to_mat(root_quat)
        pos, mat = root_pos[:, None], root_mat[:, None]
        positions, mats = [pos], [mat]
        if with_vel:
            qd_pad = torch.cat([qd_full, zero], dim=1)
            w0 = matvec(root_mat, root_ang_vel)
            w, vo = w0[:, None], (root_lin_vel - torch.cross(w0, root_pos, dim=-1))[:, None]
            ang_vels, origin_vels = [w], [vo]
        for level in self.levels:
            parent = level.parent
            parent_pos, parent_mat = pos[:, parent], mat[:, parent]
            pos = parent_pos + matvec(parent_mat, level.offset_pos)
            mat = matmul(parent_mat, level.offset_mat)
            if with_vel:
                w, vo = w[:, parent], vo[:, parent]
            for s in range(level.joint_col.shape[1]):
                angle = q_pad[:, level.joint_col[:, s]]
                axis_world = matvec(mat, level.axis[:, s])
                anchor_world = pos + matvec(mat, level.anchor[:, s])
                sin, cos = torch.sin(angle)[..., None, None], torch.cos(angle)[..., None, None]
                rotation = level.eye + sin * level.skew[:, s] + (1 - cos) * level.skew2[:, s]
                mat_hinge = matmul(mat, rotation)
                pos_hinge = anchor_world - matvec(mat_hinge, level.anchor[:, s])
                pos_slide = pos + axis_world * angle[..., None]
                slide = level.is_slide[:, s]
                mat = torch.where(slide[None, :, None, None], mat, mat_hinge)
                pos = torch.where(slide[None, :, None], pos_slide, pos_hinge)
                if with_vel:
                    joint_twist = axis_world * qd_pad[:, level.joint_col[:, s]][..., None]
                    w = w + joint_twist * ~slide[None, :, None]
                    vo = vo + torch.where(slide[None, :, None], joint_twist,
                                          torch.cross(anchor_world, joint_twist, dim=-1))
            positions.append(pos)
            mats.append(mat)
            if with_vel:
                ang_vels.append(w)
                origin_vels.append(vo)
        xpos, xmat = torch.cat(positions, 1), torch.cat(mats, 1)
        out = {"xpos": xpos, "xmat": xmat, "xipos": xpos + matvec(xmat, self.body_com)}
        if with_vel:
            w_all, vo_all = torch.cat(ang_vels, 1), torch.cat(origin_vels, 1)
            out.update(w=w_all, vo=vo_all, vcom=vo_all + torch.cross(w_all, out["xipos"], dim=-1))
        return out
