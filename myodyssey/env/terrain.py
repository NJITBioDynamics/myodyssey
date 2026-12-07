"""Box terrain (steps, stairs, ramps, seats) and the heightmap the policy observes.

Each terrain clip comes with up to K boxes (x, y, z, half sizes, yaw, pitch) in clip coordinates. The scene holds K
mocap box slots, compiled at the largest size each slot takes in the dataset; every reset moves a world's slots to
the boxes of its clip and sets their sizes. Unused slots are parked far below the floor.

The heightmap is an 11 x 11 grid of terrain heights at 0.1 m spacing around the root, aligned with the heading of
the root body's x axis. It is computed in closed form from the boxes, so the same function serves the simulator
and the imagined rollouts of the world model.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from myodyssey.body.rotations import quat_to_mat

PARK_Z = -50.0  # height of unused box slots
PARK_HALF = 0.01
BOX_GROUP = 5  # geom group of the boxes
GRID_SIZE = 1.0  # m, side of the square heightmap grid
GRID_SPACING = 0.1


def box_table(data) -> np.ndarray | None:
    """[C, K, 8] boxes of every clip of a motion file (unused slots parked), or None without terrain."""
    if "terrain_boxes" not in data:
        return None
    return np.asarray(data["terrain_boxes"], dtype=np.float32)


def add_box_slots(spec: mujoco.MjSpec, half_sizes: np.ndarray) -> None:
    """K mocap box slots with the floor's contact properties, at the given (largest) half sizes [K, 3]."""
    floor = spec.geom("floor")
    for k, half in enumerate(half_sizes):
        body = spec.worldbody.add_body(name=f"box_{k}", mocap=True, pos=[0.0, 0.0, PARK_Z])
        geom = body.add_geom(name=f"box_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[float(x) for x in half])
        geom.contype, geom.conaffinity, geom.group = 1, 1, BOX_GROUP
        geom.rgba = [0.55, 0.50, 0.45, 1.0]
        geom.friction, geom.solref, geom.solimp, geom.condim = floor.friction, floor.solref, floor.solimp, floor.condim


def box_quat(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Orientation Rz(yaw) Ry(pitch), wxyz."""
    cy, sy, cp, sp = torch.cos(yaw / 2), torch.sin(yaw / 2), torch.cos(pitch / 2), torch.sin(pitch / 2)
    return torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], -1)


def surface_height(boxes: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Height of the top surface under points (x, y) [N, P] for per-sample boxes [N, K, 8]; 0 off the boxes.

    The height is where a vertical ray from above first meets a box (the highest point of the box above (x, y)).
    """
    b = boxes[:, None]  # [N, 1, K, 8]
    pos, size, yaw, pitch = b[..., 0:3], b[..., 3:6], b[..., 6], b[..., 7]
    dx, dy = x[..., None] - pos[..., 0], y[..., None] - pos[..., 1]
    cy, sy, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch)
    q = cy * dx + sy * dy  # along the box's x axis (before pitch)
    inf = torch.full_like(dx, math.inf)
    lo, hi = -inf, inf
    # the vertical line through (x, y) inside the pitched slab, along the box's x and z axes
    for offset, direction, half in ((cp * q + sp * pos[..., 2], -sp, size[..., 0]),
                                    (sp * q - cp * pos[..., 2], cp, size[..., 2])):
        direction = direction.expand_as(offset)
        half = half.expand_as(offset)
        flat = direction.abs() < 1e-12
        safe = torch.where(flat, torch.ones_like(direction), direction)
        e0, e1 = (-half - offset) / safe, (half - offset) / safe
        miss = flat & (offset.abs() > half)
        lo = torch.where(flat, torch.where(miss, inf, lo), torch.maximum(lo, torch.minimum(e0, e1)))
        hi = torch.where(flat, torch.where(miss, -inf, hi), torch.minimum(hi, torch.maximum(e0, e1)))
    lateral = (-sy * dx + cy * dy).abs() <= size[..., 1]
    h = torch.where(lateral & (lo <= hi), hi, torch.zeros_like(hi))
    return h.amax(-1).clamp(min=0.0)


class Heightmap:
    """Terrain heights around the root, scaled for the networks.

    Args:
        boxes: [C, K, 8] box table of the dataset (device tensor).
        scale: heights are divided by it (the standard deviation of the heights over the terrain clips) and
            clipped to +-10.
    """

    def __init__(self, boxes: torch.Tensor, scale: float):
        self.boxes = boxes
        self.scale = float(scale)
        device = boxes.device
        side = torch.arange(-GRID_SIZE / 2, GRID_SIZE / 2 + GRID_SPACING * 0.5, GRID_SPACING, device=device,
                            dtype=torch.float32)
        gx, gy = torch.meshgrid(side, side, indexing="xy")
        self.grid = torch.stack([gx.flatten(), gy.flatten()], -1)  # [P, 2], x fastest
        self.dim = self.grid.shape[0]

    def heights(self, root_pos: torch.Tensor, root_quat: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
        """Unscaled heights [N, P] at the grid points around the root (m)."""
        c, s = _grid_heading(quat_to_mat(root_quat))
        ox, oy = self.grid[:, 0], self.grid[:, 1]
        px = root_pos[:, :1] + c[:, None] * ox - s[:, None] * oy
        py = root_pos[:, 1:2] + s[:, None] * ox + c[:, None] * oy
        return surface_height(self.boxes[clip], px, py)

    def __call__(self, root_pos: torch.Tensor, root_quat: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
        """Network input [N, P]."""
        return (self.heights(root_pos, root_quat, clip) / self.scale).clamp(-10.0, 10.0)


def _grid_heading(rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of the direction the heightmap grid faces: the horizontal direction of the root body's x axis,
    or of its y axis turned by -90 degrees when the x axis is close to vertical.

    This follows the ray-cast heightmap the paper's policy was trained with, not the walking heading of
    myodyssey.body.rotations.heading_frame (they differ by a fixed angle for this model).
    """
    x = rot[:, :2, 0]
    norm = x.norm(dim=1)
    y = rot[:, :2, 1]
    from_y = torch.stack([y[:, 1], -y[:, 0]], -1) / y.norm(dim=1, keepdim=True).clamp(min=1e-6)
    x = torch.where((norm < 0.1)[:, None], from_y, x / norm.clamp(min=1e-6)[:, None])
    return x[:, 0], x[:, 1]
