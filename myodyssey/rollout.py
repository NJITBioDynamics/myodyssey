"""Play reference clips with a policy and record what the body does, frame by frame.

The policy runs in the MuJoCo Warp simulation from the first frame of each clip to its end, without early
termination. Muscle forces, joint torques and ground reaction forces of the recorded states are then computed with
MuJoCo on the CPU, so that every quantity follows MuJoCo's own definitions.
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import torch

from myodyssey.body.model import FOOT_BODIES, scene_spec
from myodyssey.env.terrain import BOX_GROUP, add_box_slots, box_quat

RESTING, ACTIVE = np.array([0.85, 0.85, 0.82, 1.0]), np.array([0.85, 0.08, 0.08, 1.0])  # muscle colors
FULL_COLOR_ACTIVATION = 0.6  # activations at or above this are drawn fully red
from myodyssey.env.tracking_env import EnvConfig, TrackingEnv, excitation
from myodyssey.learning.models import load_checkpoint, models_from_checkpoint


@torch.no_grad()
def play(checkpoint_path: str, motions_path: str, spawn_path: str, clips: list[str],
         device: str = "cuda:0") -> list[dict[str, np.ndarray]]:
    """Recordings of the given clips, played in parallel.

    Each recording holds, at the control rate (100 Hz) from the start of the clip:
        time [T], qpos [T, nq], qvel [T, nv]: simulated states;
        excitation, activation, muscle_force [T, n_muscles]: muscle commands, activations and tendon forces (N,
            negative when pulling);
        joint_torque [T, n_joints]: generalized force of the muscles on every hinge and slide joint (N m or N);
        grf_left, grf_right [T, 3]: force of the ground and the boxes on each foot, world frame (N);
        body_pos, reference_body_pos [T, 15, 3]: simulated and reference positions of the tracked bodies;
        deviation [T]: their mean distance (m);
    the names of the muscles, joints and tracked bodies, and the clip's boxes [K, 8] on terrain.
    """
    torch.set_float32_matmul_precision("high")  # as in training and evaluation
    checkpoint = load_checkpoint(checkpoint_path, device, policy_only=True)
    env = TrackingEnv(motions_path, spawn_path, device, EnvConfig(n_envs=len(clips), episode_seconds=1e6),
                      termination_distance=float("inf"))
    models = models_from_checkpoint(checkpoint, env.model, env.motions, env.dt, device)
    models.policy.eval()
    names = env.motions.clip_names
    ids = np.array([names.index(c) for c in clips])
    env.reset(torch.arange(len(clips), device=env.device), ids, np.zeros(len(clips), dtype=np.float32))
    env.sim.forward()

    d = env.sim.data
    frames = {key: [] for key in ("time", "qpos", "qvel", "excitation", "activation", "reference_body_pos")}
    prev = models.policy.initial_action.expand(len(clips), -1).clone()
    n_steps = int(np.floor(env.motions.clip_lengths[ids].max() / env.dt))
    # A world's recording ends with the step that ends its episode: env.step resets the world at once, so the frames
    # after it belong to a new episode (the clip time sums dt in float32 and can pass the clip's length a step early).
    ended = torch.zeros(len(clips), dtype=torch.bool, device=env.device)
    n_frames = torch.zeros(len(clips), dtype=torch.long, device=env.device)
    for _ in range(n_steps + 1):
        ref = env.motions.lerp(env.motions.body_pos_t, env.motions.position(env.clip, env.time))
        frames["time"].append(env.time.clone())
        frames["qpos"].append(d.qpos.clone())
        frames["qvel"].append(d.qvel.clone())
        frames["activation"].append(d.act[:, env.act_adr].clone())
        frames["reference_body_pos"].append(ref + env.offset[:, None])
        state = env.body_state(models.kinematics)
        fk = models.task.forward_kinematics(state)
        action = models.policy(models.task.observation(state, fk, env.clip, env.time, env.offset, excitation(prev)))
        frames["excitation"].append(excitation(action).clamp(0, 1))
        n_frames += (~ended).long()
        failed, truncated = env.step(action)
        ended |= failed | truncated
        prev = action
    stacked = {key: torch.stack(value, 1).cpu().numpy() for key, value in frames.items()}

    recordings = []
    for k, clip in enumerate(ids):
        n = int(n_frames[k])
        recording = {key: value[k, :n] for key, value in stacked.items()}
        boxes = env.boxes[clip].cpu().numpy() if env.boxes is not None else np.zeros((0, 8), np.float32)
        recording.update(_dynamics(env, recording, boxes))
        recording["boxes"] = boxes
        error = recording["body_pos"] - recording["reference_body_pos"]
        recording["deviation"] = np.linalg.norm(error, axis=-1).mean(-1)
        recording["clip"] = names[clip]
        recordings.append(recording)
    return recordings


def _dynamics(env: TrackingEnv, recording: dict, boxes: np.ndarray) -> dict[str, np.ndarray]:
    """Muscle forces, joint torques, ground reaction forces and tracked-body positions of the recorded states."""
    m = copy.deepcopy(env.model)
    d = mujoco.MjData(m)
    _place_boxes(m, d, boxes)
    foot_bodies = {side: {m.body(b).id for b in FOOT_BODIES if b.endswith(side)} for side in ("_l", "_r")}
    root = m.body_rootid[m.body(FOOT_BODIES[0]).id]
    human = {b for b in range(m.nbody) if m.body_rootid[b] == root}
    joints = [j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    dofs = [m.jnt_dofadr[j] for j in joints]
    tracked = env.tracked.cpu().numpy()
    act_adr = env.act_adr.cpu().numpy()
    out = {key: [] for key in ("muscle_force", "joint_torque", "grf_left", "grf_right", "body_pos")}
    for t in range(len(recording["time"])):
        d.qpos[:], d.qvel[:] = recording["qpos"][t], recording["qvel"][t]
        d.act[act_adr] = recording["activation"][t]
        d.ctrl[:] = recording["excitation"][t]
        mujoco.mj_forward(m, d)
        out["muscle_force"].append(d.actuator_force.copy())
        out["joint_torque"].append(d.qfrc_actuator[dofs].copy())
        out["body_pos"].append(d.xpos[tracked].copy())
        grf = {"_l": np.zeros(3), "_r": np.zeros(3)}
        force = np.zeros(6)
        for i in range(d.ncon):
            contact = d.contact[i]
            body1, body2 = m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2]
            if (body1 in human) == (body2 in human):  # not a contact between the body and the support
                continue
            for side, feet in foot_bodies.items():
                if body1 not in feet and body2 not in feet:
                    continue
                mujoco.mj_contactForce(m, d, i, force)
                world = contact.frame.reshape(3, 3).T @ force[:3]  # the force on geom2, along its normal
                grf[side] += world if body2 in feet else -world
        out["grf_left"].append(grf["_l"])
        out["grf_right"].append(grf["_r"])
    result = {key: np.array(value, dtype=np.float32) for key, value in out.items()}
    result["muscle_names"] = np.array([m.actuator(i).name for i in range(m.nu)])
    result["joint_names"] = np.array([m.joint(j).name for j in joints])
    result["body_names"] = np.array([m.body(b).name for b in tracked])
    return result


def render(recording: dict, path: str, width: int = 1280, height: int = 720, fps: int = 50) -> None:
    """MP4 video of a recording, muscles from light gray (resting) to red (active), the camera following the body.

    Needs an OpenGL context (on a server without display, MUJOCO_GL=egl) and imageio with ffmpeg.
    """
    import imageio

    spec = scene_spec()
    boxes = recording["boxes"]
    if len(boxes):
        add_box_slots(spec, boxes[:, 3:6])
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    d = mujoco.MjData(m)
    _place_boxes(m, d, boxes)
    every = max(1, int(round(1 / (fps * float(recording["time"][1] - recording["time"][0])))))
    renderer = mujoco.Renderer(m, height, width)
    option = mujoco.MjvOption()
    option.geomgroup[BOX_GROUP] = True
    tendons = m.actuator_trnid[:, 0]
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 4.0, 120.0, -15.0
    lookat = recording["qpos"][0, 0:3].copy()
    with imageio.get_writer(path, fps=fps, quality=8, macro_block_size=8) as writer:
        for t in range(0, len(recording["time"]), every):
            d.qpos[:] = recording["qpos"][t]
            share = np.clip(recording["activation"][t] / FULL_COLOR_ACTIVATION, 0.0, 1.0)[:, None]
            m.tendon_rgba[tendons] = (1 - share) * RESTING + share * ACTIVE
            mujoco.mj_forward(m, d)
            lookat = 0.9 * lookat + 0.1 * recording["qpos"][t, 0:3]  # a smoothly following camera
            camera.lookat[:] = [lookat[0], lookat[1], 0.9]
            renderer.update_scene(d, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # shadow maps flicker on the steps and the bones
            writer.append_data(renderer.render())
    renderer.close()


def view(recording: dict) -> None:
    """Replay a recording in MuJoCo's interactive viewer, in real time and in a loop, until its window is closed.

    The camera follows the body and can be turned and zoomed with the mouse, and the space bar pauses the replay.
    Muscles are colored as in render(), and the viewer's Control panel shows the excitations the policy sent to the
    muscles. Needs a display.
    """
    import threading
    import time

    import mujoco.viewer

    spec = scene_spec()
    boxes = recording["boxes"]
    if len(boxes):
        add_box_slots(spec, boxes[:, 3:6])
    m = spec.compile()
    m.light_castshadow[:] = 0  # shadow maps flicker on the steps and the bones, as in render()
    d = mujoco.MjData(m)
    _place_boxes(m, d, boxes)
    tendons = m.actuator_trnid[:, 0]
    dt = float(recording["time"][1] - recording["time"][0])
    root = m.body_rootid[m.body(FOOT_BODIES[0]).id]
    paused = threading.Event()

    def key(keycode: int) -> None:
        if keycode == 32:  # space
            paused.clear() if paused.is_set() else paused.set()

    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(m, d, key_callback=key)
    window_threads = set(threading.enumerate()) - before  # the viewer runs its window in a thread of its own
    try:
        viewer.opt.geomgroup[BOX_GROUP] = True
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = root
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.0, 120.0, -15.0
        t = 0
        while viewer.is_running():
            start = time.time()
            with viewer.lock():
                d.qpos[:] = recording["qpos"][t]
                d.act[m.actuator_actadr] = recording["activation"][t]
                d.ctrl[:] = recording["excitation"][t]
                share = np.clip(recording["activation"][t] / FULL_COLOR_ACTIVATION, 0.0, 1.0)[:, None]
                m.tendon_rgba[tendons] = (1 - share) * RESTING + share * ACTIVE
                mujoco.mj_forward(m, d)
            viewer.sync()
            if not paused.is_set():
                t = (t + 1) % len(recording["time"])
            time.sleep(max(0.0, dt - (time.time() - start)))
    finally:
        viewer.close()
        for thread in window_threads:  # wait until the window is gone: glfw is shut down at exit, under it
            thread.join(timeout=10)


def _place_boxes(m: mujoco.MjModel, d: mujoco.MjData, boxes: np.ndarray) -> None:
    """Put the box slots of a scene (CPU model and data) at a clip's boxes [K, 8]."""
    if not len(boxes):
        return
    quat = box_quat(torch.as_tensor(boxes[:, 6]), torch.as_tensor(boxes[:, 7])).numpy()
    for k in range(len(boxes)):
        m.geom_size[m.geom(f"box_{k}").id] = boxes[k, 3:6]
        mocap = m.body_mocapid[m.body(f"box_{k}").id]
        d.mocap_pos[mocap], d.mocap_quat[mocap] = boxes[k, 0:3], quat[k]
