"""Rotation helpers (wxyz quaternions, 3 x 3 matrices), written elementwise so that torch.compile can fuse them."""

import torch


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrix [..., 3, 3] of a wxyz quaternion, normalized first."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def matvec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """m [..., 3, 3] times v [..., 3], with broadcasting."""
    return (m * v[..., None, :]).sum(-1)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [..., 3, 3] times b [..., 3, 3], with broadcasting."""
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product a * b of wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate (inverse of a unit quaternion)."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_from_rotvec(r: torch.Tensor) -> torch.Tensor:
    """Unit quaternion of a rotation vector, with a series near zero so that the gradient stays smooth."""
    angle = r.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    k = torch.where(angle > 1e-4, torch.sin(half) / angle.clamp(min=1e-12), 0.5 - angle * angle / 48)
    return torch.cat([torch.cos(half), r * k], dim=-1)


def rotvec_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Rotation vector of a quaternion, with the angle in [0, pi]."""
    q = q / q.norm(dim=-1, keepdim=True)
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = v.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(s, q[..., :1])
    k = torch.where(s > 1e-6, angle / s.clamp(min=1e-12), 2.0 + 0 * s)
    return v * k


def heading_frame(rot: torch.Tensor) -> torch.Tensor:
    """Rotation about the world z axis [N, 3, 3] that carries the world x axis to the heading of `rot` [N, 3, 3].

    The heading is the direction of the body x axis projected on the ground.
    """
    yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(-1, 3, 3)


def rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """v [N, 3] rotated by the inverse of the wxyz quaternions q [N, 4]."""
    xyz = q[:, 1:]
    t = xyz.cross(v, dim=-1) * 2
    return v - q[:, 0:1] * t + xyz.cross(t, dim=-1)
