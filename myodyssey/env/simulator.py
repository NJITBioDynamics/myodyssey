"""Batched MuJoCo Warp simulation with torch views of its arrays and CUDA graphs for step, forward and reset."""

from __future__ import annotations

import gc
from contextlib import contextmanager

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp


class TorchView:
    """Attribute access to the arrays of a MuJoCo Warp model or data as zero-copy torch tensors."""

    def __init__(self, struct):
        object.__setattr__(self, "_struct", struct)
        object.__setattr__(self, "_cache", {})

    def __getattr__(self, name: str) -> torch.Tensor:
        cache = self._cache
        array = getattr(self._struct, name)
        if name not in cache or cache[name][0] is not array:
            cache[name] = (array, wp.to_torch(array))
        return cache[name][1]

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError("write into the tensors in place, e.g. data.qpos[ids] = ...")


@contextmanager
def _no_gc():
    """Garbage collection inside a graph capture could record the destructor of an old graph into the new one."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class Simulator:
    """`n_worlds` independent copies of one compiled model, stepped in parallel on the GPU.

    Args:
        model: compiled MuJoCo model. Its options (timestep, solver and so on) are used as they are.
        n_worlds: number of parallel worlds.
        device: CUDA device, e.g. "cuda:0".
        nconmax: contacts allocated per world.
        njmax: constraint rows allocated per world.
        contact_sensor_maxmatch: contacts considered per contact sensor.
    """

    def __init__(self, model: mujoco.MjModel, n_worlds: int, device: str, nconmax: int = 96, njmax: int = 768,
                 contact_sensor_maxmatch: int = 64):
        self.n_worlds = n_worlds
        self.device = device
        self.wp_device = wp.get_device(device)
        mj_data = mujoco.MjData(model)
        mujoco.mj_forward(model, mj_data)
        with wp.ScopedDevice(self.wp_device):
            self.wp_model = mjwarp.put_model(model)
            self.wp_model.opt.contact_sensor_maxmatch = contact_sensor_maxmatch
            self.wp_data = mjwarp.put_data(model, mj_data, nworld=n_worlds, nconmax=nconmax, njmax=njmax)
            self._reset_mask_wp = wp.zeros(n_worlds, dtype=bool)
        self._reset_mask = wp.to_torch(self._reset_mask_wp)
        self.model = TorchView(self.wp_model)
        self.data = TorchView(self.wp_data)
        self._graphs: dict[str, wp.Graph] = {}
        self.capture()

    def capture(self) -> None:
        """(Re)capture the CUDA graphs. Needed again after model arrays are replaced (expand_model_fields)."""
        self._graphs = {}
        with _no_gc(), wp.ScopedDevice(self.wp_device):
            for name, fn in (("step", self._step), ("forward", self._forward), ("kinematics", self._kinematics),
                             ("reset", self._reset)):
                with wp.ScopedCapture() as capture:
                    fn()
                self._graphs[name] = capture.graph

    def expand_model_fields(self, fields: tuple[str, ...]) -> None:
        """Give each world its own copy of the named model fields (e.g. geom_size), then recapture the graphs."""
        for name in fields:
            array = getattr(self.wp_model, name)
            shape = (self.n_worlds, *array.shape[1:])
            expanded = wp.empty(shape, dtype=array.dtype, device=self.wp_device)
            wp.to_torch(expanded)[:] = wp.to_torch(array)[0]
            setattr(self.wp_model, name, expanded)
        self.capture()

    def step(self) -> None:
        """One physics step of every world."""
        self._launch("step")

    def forward(self) -> None:
        """Recompute all derived quantities (positions, contacts, forces) without advancing time."""
        self._launch("forward")

    def kinematics(self) -> None:
        """Recompute body and geom frames only."""
        self._launch("kinematics")

    def reset(self, ids: torch.Tensor) -> None:
        """Reset the given worlds to the model defaults (qpos0, zero velocity, activation, control and mocap)."""
        self._reset_mask.fill_(False)
        self._reset_mask[ids] = True
        self._launch("reset")

    def _launch(self, name: str) -> None:
        with wp.ScopedDevice(self.wp_device):
            wp.capture_launch(self._graphs[name])

    def _step(self) -> None:
        mjwarp.step(self.wp_model, self.wp_data)

    def _forward(self) -> None:
        mjwarp.forward(self.wp_model, self.wp_data)

    def _kinematics(self) -> None:
        mjwarp.kinematics(self.wp_model, self.wp_data)

    def _reset(self) -> None:
        mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)
