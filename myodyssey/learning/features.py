"""Proprioceptive features in the heading frame of the root, shared by the policy and the world model."""

from __future__ import annotations

import torch

from myodyssey.body.rotations import heading_frame, quat_to_mat


def proprioception_dim(n_independent: int, n_bodies: int) -> int:
    """Size of the proprioceptive features: root height, tilt, root linear and angular velocity, joint angles and
    velocities, body positions and velocities."""
    return 1 + 6 + 3 + 3 + 2 * n_independent + 6 * n_bodies


def proprioception(state: dict[str, torch.Tensor], fk: dict[str, torch.Tensor], bodies: torch.Tensor):
    """Heading-invariant features of the body.

    Args:
        state: split state (see StateLayout).
        fk: forward kinematics of the state (Kinematics.forward with velocities).
        bodies: indices of the bodies whose positions and velocities are observed.

    Returns:
        A dict with root height [N, 1], tilt (first two columns of the root orientation in the heading frame)
        [N, 6], root linear velocity [N, 3], body positions relative to the root [N, 3 * n_bodies] and body
        center-of-mass velocities [N, 3 * n_bodies], all in the heading frame, and the heading frame [N, 3, 3] with
        its transpose (world to heading frame).
    """
    rot = quat_to_mat(state["root_quat"])
    heading = heading_frame(rot)
    to_heading = heading.transpose(1, 2)
    root = state["root_pos"]
    tilt = (to_heading @ rot)[:, :, :2].reshape(-1, 6)
    lin_vel = (to_heading @ state["root_lin_vel"][..., None]).squeeze(-1)
    body_pos = (to_heading[:, None] @ (fk["xpos"][:, bodies] - root[:, None])[..., None]).squeeze(-1).flatten(1)
    body_vel = (to_heading[:, None] @ fk["vcom"][:, bodies][..., None]).squeeze(-1).flatten(1)
    # the height is taken last on purpose: the order of the operations sets the order in which autograd sums the
    # gradients of the root position, and this order reproduces the gradients of the paper's training bit for bit
    return {"height": root[:, 2:3], "tilt": tilt, "lin_vel": lin_vel, "body_pos": body_pos, "body_vel": body_vel,
            "heading": heading, "to_heading": to_heading}
