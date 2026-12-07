"""Left-right mirror images of reference clips, derived from the body model.

The world is mirrored across its xz plane (y -> -y), and a mirrored clip shows the reflection of the moving body:

- every body moves to the mirror image of its partner (name suffix _l <-> _r; bodies on the midline map to
  themselves);
- the root orientation R becomes Mw R Mb, with Mw = diag(1, -1, 1) and Mb the body's own left-right reflection in
  the root frame (along the root axis on which the two hip joints lie apart), so that it stays a rotation;
- every joint takes the angle of its partner, q'(j') = s_j q(j). The sign s_j is found from the model, never
  typed in: the joint is moved alone, and the sign is the one for which the forward kinematics of the mirrored
  pose equals the mirror image of the pose's forward kinematics (body origins and centers of mass);
- every muscle takes the activation of its partner (legs and trunk *_r <-> *_l, arms X <-> X_left);
- boxes (x, y, z, half sizes, yaw, pitch) get y -> -y and yaw -> -yaw: Mw Rz(yaw) Ry(pitch) Mw = Rz(-yaw) Ry(pitch),
  and a box is its own mirror image.

The model is left-right symmetric to about 1 mm (the hands), which is the error floor of `MirrorMap.check`.
"""

from __future__ import annotations

import mujoco
import numpy as np

MW = np.diag([1.0, -1.0, 1.0])  # the world mirror
MAX_CHECK_ERROR = 3e-3  # m, bound of `MirrorMap.check`: about twice the model's own left-right asymmetry
_TEST_ANGLE, _TEST_SLIDE = 0.3, 0.004  # rad and m, the single-joint poses that find the signs


def partner(name: str) -> str:
    """Body or joint name of the other side (suffix _l <-> _r); midline names map to themselves."""
    for side, other in (("_r", "_l"), ("_l", "_r")):
        if name.endswith(side):
            return name[: -len(side)] + other
    return name


def muscle_partner(name: str, names: list[str]) -> str:
    """Muscle of the other side: legs and trunk *_r <-> *_l, arms X (right) <-> X_left."""
    if name.endswith("_left"):
        other = name[: -len("_left")]
    elif name + "_left" in names:
        other = name + "_left"
    else:
        other = partner(name)
    assert other in names, f"muscle {name} has no partner {other}"
    return other


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] of wxyz quaternions [..., 4], normalized first."""
    quat = np.asarray(quat, np.float64)
    out = np.zeros(quat.shape[:-1] + (9,))
    for q, r in zip(quat.reshape(-1, 4), out.reshape(-1, 9)):
        mujoco.mju_quat2Mat(r, q / np.linalg.norm(q))
    return out.reshape(quat.shape[:-1] + (3, 3))


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """wxyz quaternions [..., 4] (w >= 0) of rotation matrices [..., 3, 3]."""
    mat = np.asarray(mat, np.float64)
    out = np.zeros(mat.shape[:-2] + (4,))
    for r, q in zip(mat.reshape(-1, 9), out.reshape(-1, 4)):
        mujoco.mju_mat2Quat(q, r)
    return np.where(out[..., :1] < 0, -out, out)


class MirrorMap:
    """The mirror of a body model's poses, joints, bodies and muscles.

    Args:
        model: the compiled body (root free joint first).
        joint_names: joint order of the data (every non-root joint of the model, any order).
    """

    def __init__(self, model: mujoco.MjModel, joint_names: list[str]):
        m = self.model = model
        assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, "the first joint must be the root"
        self.data = mujoco.MjData(m)
        model_joints = [m.joint(j).name for j in range(1, m.njnt)]
        assert sorted(joint_names) == sorted(model_joints), "the data and the model have different joints"
        self.qpos_adr = np.array([m.jnt_qposadr[j] for j in range(1, m.njnt)])
        self.body_partner = np.array([m.body(partner(m.body(b).name)).id for b in range(m.nbody)])
        self.joint_partner = np.array([model_joints.index(partner(name)) for name in model_joints])
        self.mass_bodies = m.body_mass > 1e-3  # the centers of mass of real bodies (not the 1 g placeholders)

        # the body's own reflection: the root axis along which the hip joints lie apart (at the zero pose)
        origins, _ = self._kinematics(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(len(model_joints)))
        apart = origins[m.body("femur_l").id] - origins[m.body("femur_r").id]
        axis = int(np.argmax(np.abs(apart)))
        assert abs(apart[axis]) > 0.1 and np.abs(np.delete(apart, axis)).max() < 2e-3, apart
        self.body_mirror = np.eye(3)
        self.body_mirror[axis, axis] = -1.0

        self.sign = np.ones(len(model_joints))
        for j in range(len(model_joints)):
            q = np.zeros(len(model_joints))
            slide = m.jnt_type[j + 1] == mujoco.mjtJoint.mjJNT_SLIDE
            q[j] = _TEST_SLIDE if slide else _TEST_ANGLE
            errors = [self._single_joint_error(q, j, s) for s in (1.0, -1.0)]
            self.sign[j] = 1.0 if errors[0] <= errors[1] else -1.0

        # data columns -> mirrored data columns
        columns = [model_joints.index(name) for name in joint_names]
        self.columns = np.array(columns)
        self.column_partner = np.array([joint_names.index(model_joints[self.joint_partner[c]]) for c in columns])
        self.column_sign = self.sign[self.columns]

    # -- mirror images ------------------------------------------------------------------------------------------
    def root_quat(self, quat: np.ndarray) -> np.ndarray:
        """Mirrored root orientations [F, 4] (wxyz, w >= 0) of [F, 4]."""
        return mat_to_quat(MW @ quat_to_mat(quat) @ self.body_mirror)

    def joints(self, joint_pos: np.ndarray) -> np.ndarray:
        """Mirrored joint angles [F, J] of [F, J] (data column order)."""
        return joint_pos[:, self.column_partner] * self.column_sign[None].astype(joint_pos.dtype)

    @staticmethod
    def vectors(v: np.ndarray) -> np.ndarray:
        """Mirrored world positions or velocities [..., 3]: y -> -y."""
        v = np.array(v, copy=True)
        v[..., 1] *= -1
        return v

    @staticmethod
    def boxes(boxes: np.ndarray) -> np.ndarray:
        """Mirrored boxes [..., 8] (x, y, z, half sizes, yaw, pitch): y -> -y, yaw -> -yaw."""
        boxes = np.array(boxes, copy=True)
        boxes[..., 1] *= -1
        boxes[..., 6] *= -1
        return boxes

    @staticmethod
    def body_order(names: list[str]) -> np.ndarray:
        """Index of each body's partner in a list of body names."""
        return np.array([names.index(partner(name)) for name in names])

    @staticmethod
    def muscle_order(names: list[str]) -> np.ndarray:
        """Index of each muscle's partner in a list of muscle names."""
        return np.array([names.index(muscle_partner(name, names)) for name in names])

    # -- checks -------------------------------------------------------------------------------------------------
    def check(self, root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray) -> float:
        """Largest distance (m) between the forward kinematics of the mirrored poses and the mirror image of the
        poses' forward kinematics, over every body origin and center of mass of the given frames."""
        mirrored_pos, mirrored_quat = self.vectors(root_pos), self.root_quat(root_quat)
        mirrored_joints = self.joints(joint_pos)
        error = 0.0
        for f in range(len(joint_pos)):
            q, q_mirrored = np.zeros(len(self.sign)), np.zeros(len(self.sign))
            q[self.columns], q_mirrored[self.columns] = joint_pos[f], mirrored_joints[f]
            origins, centers = self._kinematics(root_pos[f], root_quat[f], q)
            origins2, centers2 = self._kinematics(mirrored_pos[f], mirrored_quat[f], q_mirrored)
            error = max(error, self._mismatch(origins, centers, origins2, centers2))
        return error

    def _kinematics(self, root_pos, root_quat, q):
        """Body origins and centers of mass [nbody, 3] of a pose (q in model joint order)."""
        m, d = self.model, self.data
        d.qpos[:3], d.qpos[3:7], d.qpos[self.qpos_adr] = root_pos, root_quat, q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return d.xpos.copy(), d.xipos.copy()

    def _mismatch(self, origins, centers, origins2, centers2) -> float:
        """Distance of pose 2 from the mirror image of pose 1 (each body against its partner)."""
        p = self.body_partner
        return max(np.abs(origins2[p] - origins @ MW.T).max(),
                   np.abs(centers2[p] - centers @ MW.T)[self.mass_bodies].max())

    def _single_joint_error(self, q: np.ndarray, joint: int, sign: float) -> float:
        """Mismatch of the mirrored pose when only `joint` moves and its partner takes `sign` times its angle."""
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        origins, centers = self._kinematics(np.zeros(3), identity, q)
        q2 = np.zeros_like(q)
        q2[self.joint_partner[joint]] = sign * q[joint]
        origins2, centers2 = self._kinematics(np.zeros(3), mat_to_quat(MW @ self.body_mirror), q2)
        return self._mismatch(origins, centers, origins2, centers2)
