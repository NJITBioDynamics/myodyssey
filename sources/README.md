# Sources of the training data

Everything besides the public downloads and [mocap-to-myofullbody](https://github.com/Fitz-Yuan/mocap-to-myofullbody)
that the paper's training and test data were built from: the take and clip lists of each source, the boxes of the
terrain sources and the processing settings. The commands are in [docs/data.md](../docs/data.md). None of these files
contains motion data.

| File | Contents |
| --- | --- |
| `mocap2myo.env` | the processing settings of every source (post-IK, repair, clips at 50 Hz of at least 1.12 s). `source` it before `mocap2myo run` and `mocap2myo export motion` |
| `bones_seed/flat_excluded.txt` | the 5,939 BONES-SEED takes without props (metadata `content_props` = 0) that are excluded from the flat-ground set |
| `bones_seed/calibration.txt` | the 10,082 trials used to calibrate the 1,036 BONES-SEED subjects (1,946 of them are not flat-ground takes and are converted only for the calibration) |
| `bones_seed/boxes.csv`, `bones_seed/seats.csv` | the boxes of the 3,615 takes on boxes and stairs and of the 1,214 takes on seats. The trials in each file are the takes of that set |
| `gait120/scenes.csv` | the stairs and slopes of the 2,399 Gait120 trials |
| `vielemeyer/scenes.csv` | the ramps of the 557 ramp trials that yield clips |
| `vielemeyer/anthropometrics.csv` | the height (cm) and mass (kg) of the 13 ramp subjects, from Table 1 of the article (CC BY 4.0) |
| `kit/kit108_clips.txt` | the 108 AMASS KIT clips of the flat-ground test (KINESIS's test clips, see `kit/NOTICE`) |
| `kit/kit_terrain_clips.txt` | the 173 AMASS KIT stair and slope clips of the terrain test (their box table is derived from AMASS motion and distributed as a separate Hugging Face dataset, see [docs/data.md](../docs/data.md)) |
| `kit/kit_calibration_clips.txt` | the 948 AMASS KIT clips used to calibrate the single SMPL body shared by all KIT clips |

The BONES-SEED lists use the trial names that `mocap2myo import bones-seed` gives: `<actor>[M]_<motion>`. For
example, the take `come_down_50cm_box_R_005__A053_M` becomes `A053M_come-down-50cm-box-R-005`, where M marks the
mirrored copy provided by BONES-SEED. Every source is split by subject, as listed in
[docs/splits.json](../docs/splits.json).

## Scene tables

A scene table (read by mocap-to-myofullbody through the setting `M2M_SCENE_TABLE`) lists the boxes a trial stands
on, one row per box: `trial,box,kind,x,y,z,hx,hy,hz,yaw,pitch[,floor_m]`. `box` numbers the boxes of a trial from 0.
`x,y,z` is the box center (m), `hx,hy,hz` its half sizes along its own axes and `yaw,pitch` its rotation
Rz(yaw) Ry(pitch). All are in the trial's IK frame (the lab frame scaled by the subject's IK scale), with z measured
from the trial's floor. `floor_m`, if given, is the height of that floor in the IK frame. Otherwise the floor is the
one found by the post-IK stage. A trial with only one row and no box in it has no support that could be determined,
and the export skips it. The numbers are written as the shortest decimals that read back exactly.

**BONES-SEED boxes and seats (geometry inferred).** BONES-SEED records no props, so each box was fitted to the
retargeted motion of its take. The fit finds the heights at which the feet, the hands or the seated body rest,
enlarges their footprint by a margin that depends on the kind, then shrinks the box until no body part is more than
2 cm inside it in any frame. The boxes are a plausible support for the motion, not a measurement of the props. `kind`
is one of box, stairs, over (jumped or vaulted over), chair, bench, sunbed, box_hand (hands on a box) and box_trunk
(body on a box). 162 trials have no box (no support level that could
be fitted, or a soft landing pad). Motion Data by Bones Studio (https://bones.studio/). The motion itself comes from
BONES-SEED under its license.

**Gait120 stairs and slopes** (Boo et al. 2025, Scientific Data 12:1023, CC BY 4.0). The geometry follows the article
(Fig. 1b). The stairs have four treads 600 mm deep with 100 mm rises and a top platform at 500 mm, 900 mm deep and
900 mm wide. The slope rises at 10.1° from a 10 mm lip to 500 mm over 2,750 mm and ends in a 900 mm platform. Only the
position of the unit in the lab is unknown. Because it did not move within a session, it was fitted per subject and
task on all trials together. Its direction is the mean walking direction, its lateral center follows the median pelvis
path, and its position along the walking direction minimizes a robust height residual of the stance soles (each sole
contributes at most 5 cm). Among the positions consistent with the heights, the one where the feet penetrate the boxes
least was chosen. In some sessions the lab origin lies below the floor, so the floor height (`floor_m`) was fitted
first, per subject, on its two stair tasks (the 100 mm rises make it unique on a ±5 cm grid).

**Ramps** (Vielemeyer et al. 2026, Scientific Data, CC BY 4.0). The trials are solved in the frame of the force plates
built into the ramp. The ramp is the least-squares plane through the plates' corners, placed at the height where the
soles rest in that frame. It is one box that runs from where the plane meets the lab floor to 6 m up the slope (the
article's ramp) and is 1 m wide (the width is not in the data). The box is given in the lab frame (scaled by the IK
scale), into which the export rotates the clips back. The other 46 ramp trials yield no clip.
