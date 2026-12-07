"""Starting muscle activations of reference frames by static optimization.

Motion capture gives kinematics only, so an episode that starts with all activations at zero sags until the
muscles activate. For a reference frame this module finds the activations of least sum of squares that, together
with contact forces from the support (the floor and the clip's boxes), produce the generalized forces of the
reference motion:

    M(q) qacc + bias(q, qd) - passive = J_muscle^T (f0 + gain * a) + J_contact^T lambda

on the independent coordinates (the coupled joints folded in by the coupling Jacobian), with 0 <= a <= 1 and
lambda >= 0 on the edges of friction pyramids (mu = 0.8). Any collision geom of the body but the finger bones whose
lowest point is within 2 cm of the support can carry a contact force (feet, but also the pelvis on a seat or the
hands on a box); its pyramid is turned to the normal of the nearest support surface. The six root rows are a
weighted reserve (the reference motion need not be dynamically consistent). Velocities and accelerations are finite
differences of the reference, low-pass filtered at 6 Hz.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import butter, filtfilt

FRICTION = 0.8
CONTACT_DISTANCE = 0.02  # m, geoms whose lowest point is closer than this to the support may carry contact forces
CUTOFF_HZ = 6.0  # low-pass filter of the reference velocities and accelerations
FILTER_ORDER = 4
# the bones of the fingers (rigid in the training body) carry no contact force, as in the paper
FINGER_BONES = tuple(
    f"{name}_{side}"
    for side in ("r", "l")
    for name in (
        "proximal_thumb", "distal_thumb", "2proxph", "2midph", "2distph", "3proxph", "3midph", "3distph",
        "4proxph", "4midph", "4distph", "5proxph", "5midph", "5distph",
    )
)  # fmt: skip
SHORT_CLIP_FRAMES = 27  # clips of at most this many frames are not filtered
JOINT_WEIGHT, ROOT_WEIGHT, CONTACT_REGULARIZER = 1e3, 10.0, 1e-6
N_ROOT_DOFS = 6  # the free joint, whose rows are a weighted reserve


class StaticOptimization:
    """Solver for one compiled body model (the body alone; the support is the floor z = 0 and optional boxes)."""

    def __init__(self, model: mujoco.MjModel):
        self.model = m = model
        self.data = mujoco.MjData(m)
        self.follow = {}  # dof of a coupled joint -> (dof of its source or None, polynomial, source qpos0, qpos adr)
        for e in range(m.neq):
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]:
                dependent, source = m.eq_obj1id[e], m.eq_obj2id[e]
                self.follow[m.jnt_dofadr[dependent]] = (
                    m.jnt_dofadr[source] if source >= 0 else None, m.eq_data[e][:5].copy(),
                    m.qpos0[m.jnt_qposadr[source]] if source >= 0 else 0.0,
                    m.jnt_qposadr[source] if source >= 0 else None)
        self.independent = [i for i in range(m.nv) if i not in self.follow]
        self.row_weight = np.array([ROOT_WEIGHT if i < N_ROOT_DOFS else JOINT_WEIGHT for i in self.independent])
        fingers = {m.body(name).id for name in FINGER_BONES}
        self.candidates = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                           and m.geom_bodyid[g] != 0 and m.geom_bodyid[g] not in fingers]
        edges = [[FRICTION, 0, 1], [-FRICTION, 0, 1], [0, FRICTION, 1], [0, -FRICTION, 1]]
        self.pyramid = np.array(edges) / np.sqrt(1 + FRICTION ** 2)

    def coupling_jacobian(self, q: np.ndarray) -> np.ndarray:
        """d qvel / d (independent qvel) [nv, n_independent] at configuration q."""
        m = self.model
        T = np.zeros((m.nv, len(self.independent)))
        column = {i: k for k, i in enumerate(self.independent)}
        for i in self.independent:
            T[i, column[i]] = 1.0
        for dof, (source, c, x0, source_adr) in self.follow.items():
            if source is not None:
                x = q[source_adr] - x0
                T[dof, column[source]] = c[1] + 2 * c[2] * x + 3 * c[3] * x ** 2 + 4 * c[4] * x ** 3
        return T

    def _support_point(self, geom: int, direction: np.ndarray) -> np.ndarray:
        """World point of a capsule, ellipsoid, box or sphere geom farthest along `direction`."""
        m, d = self.model, self.data
        center, R = d.geom_xpos[geom], d.geom_xmat[geom].reshape(3, 3)
        size, kind = m.geom_size[geom], m.geom_type[geom]
        u = R.T @ direction
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local = np.array([0.0, 0.0, np.sign(u[2]) * size[1]]) + size[0] * u
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            local = size ** 2 * u / np.linalg.norm(size * u)
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.sign(u) * size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            local = size[0] * u
        else:
            raise ValueError(f"unsupported geom type {kind}")
        return center + R @ local

    def clip(self, qpos: np.ndarray, fps: float, frames: np.ndarray,
             boxes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Activations [len(frames), nu] at the given frames of one clip with full configurations qpos [F, nq],
        and the relative residual of the joint (non-root) rows. boxes [K, 8]: the clip's terrain, if any."""
        boxes = np.zeros((0, 8)) if boxes is None else boxes
        m = self.model
        dt = 1.0 / fps
        n = len(qpos)
        qvel = np.zeros((n, m.nv))
        for t in range(n - 1):
            mujoco.mj_differentiatePos(m, qvel[t], dt, qpos[t], qpos[t + 1])
        qvel[-1] = qvel[-2]
        qvel = _lowpass(qvel, fps)
        qacc = _lowpass(np.gradient(qvel, dt, axis=0), fps)
        activations = np.zeros((len(frames), m.nu), np.float32)
        residual = np.zeros(len(frames), np.float32)
        for k, t in enumerate(frames):
            activations[k], residual[k] = self.frame(qpos[t], qvel[t], qacc[t], boxes)
        return activations, residual

    def frame(self, qpos: np.ndarray, qvel: np.ndarray, qacc: np.ndarray,
              boxes: np.ndarray) -> tuple[np.ndarray, float]:
        """Activations [nu] of one configuration with its velocity and acceleration, and the relative residual."""
        m, d = self.model, self.data
        d.qpos[:], d.qvel[:], d.act[:] = qpos, qvel, 0.0
        mujoco.mj_forward(m, d)
        d.qacc[:] = qacc  # after the forward pass, which overwrites qacc
        rne = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 1, rne)
        required = rne - d.qfrc_passive
        moment = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        f0 = d.actuator_force.copy()
        d.act[:] = 1.0
        mujoco.mj_fwdActuation(m, d)
        gain = d.actuator_force.copy() - f0
        d.act[:] = 0.0

        contact = self._contact_basis(boxes)
        T = self.coupling_jacobian(qpos)
        A = np.concatenate([T.T @ (moment.T * gain[None]), T.T @ contact], 1)
        b = T.T @ (required - moment.T @ f0)
        w = np.sqrt(self.row_weight)[:, None]
        n_muscles, n_contact = m.nu, contact.shape[1]
        C = np.concatenate([w * A, np.c_[np.eye(n_muscles), np.zeros((n_muscles, n_contact))],
                            np.c_[np.zeros((n_contact, n_muscles)), np.sqrt(CONTACT_REGULARIZER) * np.eye(n_contact)]])
        rhs = np.r_[w[:, 0] * b, np.zeros(n_muscles + n_contact)]
        bounds = (np.zeros(n_muscles + n_contact), np.r_[np.ones(n_muscles), np.full(n_contact, np.inf)])
        try:
            x = lsq_linear(C, rhs, bounds=bounds, method="bvls", lsmr_tol="auto").x
        except np.linalg.LinAlgError:  # an SVD that does not converge: the same convex problem by trust region
            x = lsq_linear(C, rhs, bounds=bounds, method="trf", lsmr_tol="auto", tol=1e-10, max_iter=5000).x
        r = A @ x - b
        joints = np.array([i >= N_ROOT_DOFS for i in self.independent])
        return x[:n_muscles], float(np.linalg.norm(r[joints]) / max(np.linalg.norm(b[joints]), 1e-6))

    def _contact_basis(self, boxes: np.ndarray) -> np.ndarray:
        """Generalized forces [nv, 4 * contacts] of unit forces along the friction-pyramid edges of every geom
        within CONTACT_DISTANCE of the support, at the configuration in self.data."""
        m, d = self.model, self.data
        columns = []
        for g in self.candidates:
            # the geom's lowest point, then its point farthest along the normal of the nearest support surface
            p = self._support_point(g, np.array([0.0, 0.0, -1.0]))
            distance, normal = signed_distance(boxes, p)
            p = self._support_point(g, -normal)
            distance, normal = signed_distance(boxes, p)
            if distance < CONTACT_DISTANCE:
                center = d.geom_xpos[g]
                point = center - float((center - p) @ normal) * normal
                jacobian = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jacobian, None, point, m.geom_bodyid[g])
                columns.append(jacobian.T @ (self.pyramid @ _rotation_to(normal).T).T)
        return np.concatenate(columns, 1) if columns else np.zeros((m.nv, 0))


def _lowpass(x: np.ndarray, fps: float) -> np.ndarray:
    """Zero-phase Butterworth low-pass along time."""
    b, a = butter(FILTER_ORDER, CUTOFF_HZ / (fps / 2))
    return filtfilt(b, a, x, axis=0) if len(x) > SHORT_CLIP_FRAMES else x


def signed_distance(boxes: np.ndarray, point: np.ndarray) -> tuple[float, np.ndarray]:
    """Signed distance of a point to the support (the solid floor z <= 0 and the boxes [K, 8]) and the outward
    unit normal of the nearest surface."""
    distance, normal = float(point[2]), np.array([0.0, 0.0, 1.0])
    if len(boxes) == 0:
        return distance, normal
    pos, size, yaw, pitch = boxes[:, 0:3], boxes[:, 3:6], boxes[:, 6], boxes[:, 7]
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    zero = np.zeros_like(cy)
    R = np.stack([np.stack([cy * cp, -sy, cy * sp], -1), np.stack([sy * cp, cy, sy * sp], -1),
                  np.stack([-sp, zero, cp], -1)], -2)  # [K, 3, 3] world from box
    local = ((point - pos)[:, :, None] * R).sum(-2)  # R^T (point - pos), [K, 3]
    sign = np.where(local >= 0, 1.0, -1.0)
    q = np.abs(local) - size
    outside = np.maximum(q, 0.0)
    outside_norm = np.sqrt((outside ** 2).sum(-1))
    box_distance = outside_norm + np.minimum(q.max(-1), 0.0)
    # gradient in the box frame: outside along the clamped offset, inside along the axis of the nearest face
    gradient = np.where((outside_norm > 1e-12)[:, None],
                        outside / np.where(outside_norm > 1e-12, outside_norm, 1.0)[:, None],
                        np.eye(3)[np.argmax(q, -1)]) * sign
    nearest = int(np.argmin(box_distance))
    if box_distance[nearest] < distance:
        return float(box_distance[nearest]), R[nearest] @ gradient[nearest]
    return distance, normal


def _rotation_to(n: np.ndarray) -> np.ndarray:
    """Rotation taking e_z to the unit vector n."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(z, n), float(n @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)
