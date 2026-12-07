"""Building the models of a run and saving or loading them."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from myodyssey.body import Kinematics, MuscleGeometry, Muscles
from myodyssey.body.model import SUBSTEPS, TRACKED_BODIES
from myodyssey.env.motions import MotionLibrary
from myodyssey.env.terrain import PARK_HALF, PARK_Z, Heightmap
from myodyssey.learning.networks import Critic, Policy
from myodyssey.config import from_dict
from myodyssey.learning.task import OBSERVED_BODIES, TaskConfig, TrackingTask
from myodyssey.learning.world_model import WorldModel

CHECKPOINT_FORMAT = "myodyssey-1"  # everything needed to continue training
POLICY_FORMAT = "myodyssey-policy-1"  # only what running the policy needs (export_policy)


@dataclass
class ModelConfig:
    wm_hidden: int = 4096
    wm_depth: int = 3
    policy_hidden: tuple[int, ...] = (2048, 2048, 1024)
    critic_hidden: int = 1024
    critic_depth: int = 3
    initial_excitation: float = 0.2  # excitation of every muscle of the untrained policy
    heightmap: bool = False  # observe the terrain heightmap (terrain stage)
    heightmap_scale: float = 0.2148914413812214  # m, std of the terrain heights at the reference root poses


@dataclass
class Models:
    kinematics: Kinematics
    muscles: Muscles
    task: TrackingTask
    world_model: WorldModel
    policy: Policy
    critic: Critic


def build_models(mj_model, motions: MotionLibrary, dt: float, device: str | torch.device, geometry_pairs: torch.Tensor,
                 model_config: ModelConfig | None = None, task_config: TaskConfig | None = None,
                 n_substeps: int = SUBSTEPS) -> Models:
    """Body model, task and networks for a compiled scene. The geometry surrogate starts with the given
    moment-arm pairs; its weights come from a fitted geometry file or a checkpoint."""
    mc = model_config or ModelConfig()
    kinematics = Kinematics(mj_model, device, keep_bodies=tuple(dict.fromkeys(TRACKED_BODIES + OBSERVED_BODIES)))
    muscles = Muscles(mj_model, device)
    geometry = MuscleGeometry(kinematics, muscles.n, geometry_pairs.to(device)).to(device)
    heightmap = None
    if mc.heightmap:  # clips without boxes (a flat dataset) see flat ground
        boxes = motions.terrain_boxes
        if boxes is None:
            boxes = torch.tensor([[[0.0, 0.0, PARK_Z, PARK_HALF, PARK_HALF, PARK_HALF, 0.0, 0.0]]]).expand(
                motions.n_clips, 1, 8)
        heightmap = Heightmap(torch.as_tensor(boxes, device=device), mc.heightmap_scale)
    task = TrackingTask(kinematics, muscles, geometry, motions, dt, task_config, heightmap)
    extra = task.terrain_dim
    world_model = WorldModel(kinematics, muscles, geometry, task.observed, hidden=mc.wm_hidden, depth=mc.wm_depth,
                             n_substeps=n_substeps, extra_inputs=extra).to(device)
    policy = Policy(task.obs_dim, muscles.n, hidden=tuple(mc.policy_hidden), u0=mc.initial_excitation,
                    extra_inputs=extra).to(device)
    critic = Critic(task.obs_dim, hidden=mc.critic_hidden, depth=mc.critic_depth, extra_inputs=extra).to(device)
    return Models(kinematics, muscles, task, world_model, policy, critic)


def models_from_checkpoint(checkpoint: dict, mj_model, motions: MotionLibrary, dt: float,
                           device: str | torch.device) -> Models:
    """The models of a checkpoint or of an exported policy, built with the model and task settings they were
    trained with. An exported policy leaves the world model (except its muscle-path surrogate) and the critic
    untrained."""
    config = checkpoint["config"]
    geometry = checkpoint.get("geometry") or _geometry_of(checkpoint["world_model"])
    models = build_models(mj_model, motions, dt, device, geometry["pairs"], from_dict(ModelConfig, config["model"]),
                          from_dict(TaskConfig, config["task"]))
    models.policy.load_state_dict(checkpoint["policy"])
    if checkpoint["format"] == CHECKPOINT_FORMAT:
        models.world_model.load_state_dict(checkpoint["world_model"])
        models.critic.load_state_dict(checkpoint["critic"])
    else:
        models.world_model.geometry.load_state_dict(geometry["state_dict"])
    return models


def export_policy(checkpoint: dict) -> dict:
    """The parts of a training checkpoint that running the policy needs: the policy with its observation
    normalizer, the muscle-path surrogate (the observation uses it) and the model and task settings."""
    assert checkpoint["format"] == CHECKPOINT_FORMAT
    config = checkpoint["config"]
    return {"format": POLICY_FORMAT, "policy": checkpoint["policy"],
            "geometry": _geometry_of(checkpoint["world_model"]),
            "config": {"model": config["model"], "task": config["task"]}, "iteration": checkpoint["iteration"]}


def _geometry_of(world_model_state: dict) -> dict:
    prefix = "geometry."
    state = {k[len(prefix):]: v for k, v in world_model_state.items() if k.startswith(prefix)}
    return {"pairs": state["pairs"], "state_dict": state}


def load_geometry(path: str, device: str | torch.device) -> dict:
    """A fitted geometry surrogate: {"pairs": [P, 2], "state_dict": ...}."""
    return torch.load(path, map_location=device)


def save_checkpoint(path: str, models: Models, optimizer_states: dict, iteration: int, policy_updates: int,
                    config: dict) -> None:
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "world_model": models.world_model.state_dict(),
        "policy": models.policy.state_dict(),
        "critic": models.critic.state_dict(),
        "optimizers": optimizer_states,
        "iteration": iteration,
        "policy_updates": policy_updates,
        "config": config,
    }, path)


def load_checkpoint(path: str, device: str | torch.device, policy_only: bool = False) -> dict:
    """A training checkpoint, or with `policy_only` also an exported policy."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    formats = (CHECKPOINT_FORMAT, POLICY_FORMAT) if policy_only else (CHECKPOINT_FORMAT,)
    assert checkpoint.get("format") in formats, f"{path} is not a {' or '.join(formats)} file"
    return checkpoint


def load_optimizer_state(optimizer: torch.optim.Optimizer, saved: dict) -> None:
    """Optimizer state from a checkpoint. Parameters the saved networks did not have (the zero-initialized
    heightmap inputs when the terrain stage starts from a flat checkpoint) come last and start with empty state."""
    saved = copy.deepcopy(saved)
    next_id = 1 + max((i for g in saved["param_groups"] for i in g["params"]), default=-1)
    for group, saved_group in zip(optimizer.param_groups, saved["param_groups"]):
        missing = len(group["params"]) - len(saved_group["params"])
        assert missing >= 0, "the checkpoint has more parameters than the networks"
        saved_group["params"] = list(saved_group["params"]) + list(range(next_id, next_id + missing))
        next_id += missing
    optimizer.load_state_dict(saved)
