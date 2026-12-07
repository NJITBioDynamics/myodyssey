"""The MyoFullBody model of the paper, as a MuJoCo spec.

It is built from MyoFullBody in musclemimic-models 1.0.6 (Apache-2.0) with these edits:

1. The scene of the XML (floor, lights, keyframes and every sensor except the four foot touch sensors) is removed.
2. The finger joints and the 62 finger muscles with their tendons are removed, as in MuscleMimic, which leaves
   354 muscles and 31 independent joints.
3. Four data fixes of the asset. They change only masses and muscle paths, not the kinematic tree, so motions
   retargeted to the original model stay valid:
   - the sacrum carries no mass, because the pelvis mass is already on the pelvis body (myo_sim #155);
   - head and trunk masses follow de Leva (1996) (myo_sim #138);
   - the five path sites of LTpT_T12_l are moved to the left side (myo_sim #154);
   - the elbow wrap of BIClong is removed from its path, where it only acts beyond the elbow extension limit
     (myo_sim #144).
4. The eight shoulder phantom bodies (1 g each) get an inertia of 1e-2 kg m^2 instead of 1 kg m^2.
"""

from __future__ import annotations

import mujoco
import musclemimic_models

ROOT_BODY = "Full Body"
ROOT_POS = (0.0, 0.0, 1.0)
ROOT_QUAT = (0.7071068, 0.0, 0.0, 0.7071068)

_SCENE_TEXTURES = ("texplane", "sky")
_SCENE_MATERIALS = ("MatPlane",)
_RIGHT_FINGER_MUSCLES = (
    "FDS2", "FDS3", "FDS4", "FDS5", "FDP2", "FDP3", "FDP4", "FDP5",
    "EDC2", "EDC3", "EDC4", "EDC5", "EDM", "EIP", "EPL", "EPB", "FPL", "APL", "OP",
    "RI2", "RI3", "RI4", "RI5", "LU_RB2", "LU_RB3", "LU_RB4", "LU_RB5", "UI_UB2", "UI_UB3", "UI_UB4", "UI_UB5",
)  # fmt: skip
FINGER_MUSCLES = _RIGHT_FINGER_MUSCLES + tuple(f"{name}_left" for name in _RIGHT_FINGER_MUSCLES)
FINGER_JOINTS = tuple(
    f"{name}_{side}"
    for side in ("r", "l")
    for name in (
        "cmc_flexion", "cmc_abduction", "mp_flexion", "ip_flexion",
        "mcp2_flexion", "mcp2_abduction", "mcp3_flexion", "mcp3_abduction",
        "mcp4_flexion", "mcp4_abduction", "mcp5_flexion", "mcp5_abduction",
        "md2_flexion", "md3_flexion", "md4_flexion", "md5_flexion",
        "pm2_flexion", "pm3_flexion", "pm4_flexion", "pm5_flexion",
    )
)  # fmt: skip
TRACKED_BODIES = (
    "pelvis", "tibia_l", "tibia_r", "talus_l", "talus_r", "toes_l", "toes_r", "thorax", "head",
    "humerus_l", "ulna_l", "thirdmc_l", "humerus_r", "ulna_r", "thirdmc_r",
)  # fmt: skip
FOOT_BODIES = ("calcn_l", "calcn_r", "toes_l", "toes_r")
PHANTOM_BODIES = ("clavphant", "scapphant", "humphant", "humphant1")
PHANTOM_INERTIA = 1e-2

# simulation options of the paper (physics at 500 Hz, control at 100 Hz)
TIMESTEP = 0.002
SUBSTEPS = 5


def body_spec() -> mujoco.MjSpec:
    """The body alone, without a floor."""
    spec = mujoco.MjSpec.from_file(str(musclemimic_models.get_xml_path("myofullbody")))
    _remove_scene(spec)
    _remove_fingers(spec)
    _fix_pelvis_mass(spec)
    _fix_head_and_trunk_mass(spec)
    _fix_t12_sites(spec)
    _remove_biclong_wrap(spec)
    _set_phantom_inertia(spec)
    return spec


def scene_spec() -> mujoco.MjSpec:
    """A flat floor and the body, with the simulation options of the paper (and a light and a sky for videos)."""
    spec = mujoco.MjSpec()
    spec.stat.meansize = 0.03
    _add_visuals(spec)
    floor = spec.worldbody.add_body(name="floor")
    floor.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01), material="floor")
    spec.attach(body_spec(), prefix="", frame=spec.worldbody.add_frame())
    option = spec.option
    option.timestep = TIMESTEP
    option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    option.iterations = 100
    option.ls_iterations = 50
    option.tolerance = 1e-8
    option.ls_tolerance = 0.01
    option.ccd_iterations = 50
    option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    option.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
    return spec


def _add_visuals(spec: mujoco.MjSpec) -> None:
    """A dark checkered floor material, a gradient sky and a light. They do not affect the physics."""
    checker, gradient = mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    spec.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=checker, width=512, height=512,
                     rgb1=[0.32, 0.34, 0.36], rgb2=[0.26, 0.28, 0.30])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=gradient, width=512, height=512,
                     rgb1=[0.25, 0.27, 0.30], rgb2=[0.08, 0.09, 0.10])
    material = spec.add_material(name="floor", texrepeat=[1, 1], texuniform=True, reflectance=0.05)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    light = spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0.3, -1])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL


def _one(items, name: str):
    hits = [x for x in items if x.name == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def _remove_scene(spec: mujoco.MjSpec) -> None:
    spec.njmax = spec.nconmax = spec.nuser_jnt = -1
    spec.option.timestep = TIMESTEP
    spec.nkey = 0
    for key in list(spec.keys):
        spec.delete(key)
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    for material in list(spec.materials):
        if material.name in _SCENE_MATERIALS:
            spec.delete(material)
    for texture in list(spec.textures):
        if texture.name in _SCENE_TEXTURES:
            spec.delete(texture)
    for sensor in list(spec.sensors):
        if sensor.type != mujoco.mjtSensor.mjSENS_TOUCH:
            spec.delete(sensor)
    root = spec.body(ROOT_BODY)
    root.pos, root.quat = ROOT_POS, ROOT_QUAT


def _remove_fingers(spec: mujoco.MjSpec) -> None:
    tendons = {a.target for a in spec.actuators if a.name in FINGER_MUSCLES}
    for actuator in list(spec.actuators):
        if actuator.name in FINGER_MUSCLES:
            spec.delete(actuator)
    for tendon in list(spec.tendons):
        if tendon.name in tendons:
            spec.delete(tendon)
    for joint in list(spec.joints):
        if joint.name in FINGER_JOINTS:
            spec.delete(joint)


def _fix_pelvis_mass(spec: mujoco.MjSpec) -> None:
    sacrum = _one(spec.bodies, "sacrum")
    assert abs(sacrum.mass - 7.486) < 1e-6, sacrum.mass
    sacrum.mass, sacrum.inertia, sacrum.explicitinertial = 0.0, [0.0, 0.0, 0.0], True


def _fix_head_and_trunk_mass(spec: mujoco.MjSpec) -> None:
    head = _one(spec.bodies, "head")
    assert not head.explicitinertial
    head.explicitinertial = True
    head.ipos, head.iquat = [0.00662, 0.06927, 0.0], [0.27992, 0.649, -0.27888, 0.65013]
    head.mass, head.inertia = 5.848, [0.017555, 0.016479, 0.012359]
    torso = _one(spec.bodies, "torso")
    assert torso.explicitinertial and abs(torso.mass - 18.619) < 1e-6, torso.mass
    torso.mass, torso.inertia = 14.897, [0.132, 0.12, 0.1]


def _fix_t12_sites(spec: mujoco.MjSpec) -> None:
    sites = {s.name: s for s in spec.sites}
    for suffix in ("R-P1", "R-P2", "R-P3", "R-P2_0", "R-P2_1"):
        site = sites[f"LTpT_T12_l_LTpT_t12_{suffix}"]
        right = sites[f"LTpT_T12_r_LTpT_t12_{suffix}"]
        assert site.pos[2] > 0 and abs(site.pos[2] - right.pos[2]) < 1e-9, site.name
        site.pos = [site.pos[0], site.pos[1], -site.pos[2]]


_TENDON_ATTRIBUTES = (
    "limited", "range", "stiffness", "damping", "springlength", "width", "group", "margin", "armature",
    "frictionloss", "actfrclimited", "actfrcrange", "solref_limit", "solimp_limit", "solref_friction",
    "solimp_friction", "rgba", "material", "userdata", "info",
)  # fmt: skip


def _remove_biclong_wrap(spec: mujoco.MjSpec) -> None:
    """MjSpec cannot delete one path element, so each BIClong tendon is rebuilt without the wrap.

    The rebuilt tendon moves to the end of the tendon list. Each muscle keeps its tendon (by name), and actions
    follow the actuator order, so nothing else changes.
    """
    for tendon_name, wrap_name in (("BIClong_tendon", "Elbow_BIC_BRD_ellipsoid_BIClong"),
                                   ("BIClong_tendon_left", "Elbow_BIC_BRD_ellipsoid_BIClong_left")):
        tendon = _one(spec.tendons, tendon_name)
        path = [w for w in tendon.path
                if w.type == mujoco.mjtWrap.mjWRAP_SITE or w.target.name != wrap_name]
        assert len(path) == len(tendon.path) - 1, tendon_name
        items = [(w.type, w.target.name, w.sidesite.name if w.sidesite is not None else "") for w in path]
        attributes = {}
        for a in _TENDON_ATTRIBUTES:
            value = getattr(tendon, a)
            attributes[a] = list(value) if hasattr(value, "__len__") and not isinstance(value, str) else value
        spec.delete(tendon)
        rebuilt = spec.add_tendon(name=tendon_name)
        for a, value in attributes.items():
            setattr(rebuilt, a, value)
        for wrap_type, target, sidesite in items:
            if wrap_type == mujoco.mjtWrap.mjWRAP_SITE:
                rebuilt.wrap_site(target)
            else:
                rebuilt.wrap_geom(target, sidesite)


def _set_phantom_inertia(spec: mujoco.MjSpec) -> None:
    phantoms = [b for b in spec.bodies if b.name.removesuffix("_l").removesuffix("_r") in PHANTOM_BODIES]
    assert len(phantoms) == 8, [b.name for b in phantoms]
    for body in phantoms:
        assert body.mass < 0.01, (body.name, body.mass)
        body.inertia = [PHANTOM_INERTIA] * 3
