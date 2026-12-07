# Data

How to rebuild the paper's training and test data, and the example dataset, from the public datasets. For your own
motion capture, see [Workflows](workflows.md#your-own-motions).

## Datasets

| Dataset | Used for | Get it | License |
| --- | --- | --- | --- |
| [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) | flat-ground training, boxes and seats in the terrain stage, validation and test | [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) on Hugging Face, after accepting its license | BONES-SEED license: motion data may not be redistributed, raw or retargeted |
| Gait120 ([Boo et al., 2025](https://doi.org/10.1038/s41597-025-05391-0)) | stairs and ramps in the terrain stage, validation and test | figshare, linked from the article | CC BY 4.0 |
| Ramp walking ([Vielemeyer et al., 2026](https://doi.org/10.1038/s41597-025-06535-y)) | ramps in the terrain stage, validation and test | figshare, linked from the article | CC BY 4.0 |
| KIT, from [AMASS](https://amass.is.tue.mpg.de) | test only: 108 clips on flat ground, and the stairs and slopes of KIT | AMASS website, after registration | AMASS license: no redistribution |
| Gait at five speeds ([Schreiber & Moissenet, 2019](https://doi.org/10.1038/s41597-019-0124-4)) | the example dataset only: level walking | figshare, linked from the article | CC BY 4.0 |

- The example dataset
  ([BioDynamicsLab-NJIT/myodyssey-example-retargeted](https://huggingface.co/datasets/BioDynamicsLab-NJIT/myodyssey-example-retargeted))
  already contains Gait120, the ramp dataset and the level walking of Schreiber & Moissenet, retargeted with the
  recipes below.
- BONES-SEED and AMASS cannot be redistributed: retarget them from your own download. Motion Data by Bones Studio
  (https://bones.studio/).

## Pipeline

Every source goes through three steps:

| Step | Command | Output |
| --- | --- | --- |
| 1. Retarget | `mocap2myo import`, then `mocap2myo run --to repair` | `studies/<source>/`: calibrated subjects, inverse kinematics, repaired motion |
| 2. Export | `mocap2myo export motion` | `exports/<source>/`: 50 Hz clips that pass the quality checks, and the boxes of terrain clips in `scenes.json` |
| 3. Prepare | `python scripts/prepare_dataset.py` | `data/<source>/{train,validation,test}/`: `motions.npz`, `spawn_activations.npz` |

Besides the downloaded datasets, the recipes use these files from this repository:

- [`splits.json`](splits.json): the subjects held out for validation and test in each source. All clips of a person
  stay in one set, including the mirrored BONES-SEED takes (subjects `<actor>M`).
- [`sources/`](../sources): the paper's take and clip lists, the boxes of the terrain sources (scene tables) and the
  processing settings (`mocap2myo.env`).

## Recipes

Each source is built by one command of [`scripts/make_data.sh`](../scripts/make_data.sh). Run it from this
repository's folder with its environment activated. The commands below download to `~/datasets/`. To use another
folder, change the paths. Prefix a command with `MAKE_DATA_DRY_RUN=1` to print the commands it would run without
running them, or with `IK_WORKERS=<n>` to set the number of parallel retargeting processes (default 12, about 1-2 GB
of memory each).

### Set up once

Install the retargeting tool [mocap-to-myofullbody](https://github.com/Fitz-Yuan/mocap-to-myofullbody) in a separate
environment. Then add its folder to the end of `PATH`, so that `python` still runs this repository's environment:

```bash
git clone https://github.com/Fitz-Yuan/mocap-to-myofullbody ~/mocap-to-myofullbody
python -m venv ~/mocap-to-myofullbody/.venv
~/mocap-to-myofullbody/.venv/bin/pip install -e "$HOME/mocap-to-myofullbody[c3d,gpu]"
export PATH=$PATH:$HOME/mocap-to-myofullbody/.venv/bin   # repeat in each new terminal
```

### Sources

Each recipe downloads one dataset and turns it into training and test data with one command. The last two combine
those into the example dataset and the paper's training sets. Click a name to open its recipe.

<details><summary><b>BONES-SEED</b></summary>

**Before running:** accept the license of [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed),
log in with `hf auth login`, and download the metadata, the skeletons and the motion (45 GB):

```bash
hf download bones-studio/seed --repo-type dataset --exclude "*.tar.gz" --local-dir ~/datasets/bones-seed
hf download bones-studio/seed soma_proportional.tar.gz --repo-type dataset --local-dir ~/datasets/bones-seed
```

**Command:**

```bash
bash scripts/make_data.sh bones-seed ~/datasets/bones-seed
```

**Output:** `data/bones_flat/`, `data/bones_boxes/` and `data/bones_seats/`, each with `train/`, `validation/` and
`test/`.

**Notes:**

- Flat ground: all takes without props except the 5,939 listed in `sources/bones_seed/flat_excluded.txt` (takes
  with objects, supports or other people that the metadata does not record, falls and acrobatics).
- Boxes and seats: fitted to the motion, since BONES-SEED records no props.
- Training sets: 107,248 flat-ground clips (175 h), 3,471 box clips (2.9 h), 1,062 seat clips (2.6 h).

</details>

<details><summary><b>Gait120</b></summary>

**Before running:** download the 12 zip files and `Anthropometric_Data_Participants.xlsx` of the
[release](https://doi.org/10.6084/m9.figshare.27677016) (17 GB). The zip files are read without extracting them.

```bash
mkdir -p ~/datasets/gait120
for id in 53167640 53167643 53167649 53167655 53167658 53167661 53167664 53167667 53167670 53167673 53167676 \
        53167679 54257534; do
    curl -LOJ --output-dir ~/datasets/gait120 https://ndownloader.figshare.com/files/$id
done
```

**Command:**

```bash
bash scripts/make_data.sh gait120 ~/datasets/gait120
```

**Output:** `data/gait120/`, with `train/`, `validation/` and `test/`.

**Notes:**

- Stairs and slopes: their placement is fitted to the recorded feet (`sources/gait120/scenes.csv`).
- Training set: 1,806 clips (1.19 h).

</details>

<details><summary><b>Ramp walking</b></summary>

**Before running:** download and extract the C3D files of the [release](https://doi.org/10.6084/m9.figshare.29300888)
(0.7 GB): `static_c3d.zip` and `Ref_1.zip` to `Ref_13.zip`. The release also has a second `Ref_<n>.zip` per subject
with the same trials as text files. Those are not needed.

```bash
mkdir -p ~/datasets/ramps
for id in 59344943 59344964 59344970 59344967 59345000 59344982 59344973 59344991 59344994 59344997 59344961 \
        59344976 59344979 59344988; do
    curl -L -o ~/datasets/release.zip https://ndownloader.figshare.com/files/$id
    unzip -oq ~/datasets/release.zip -d ~/datasets/ramps
done
rm ~/datasets/release.zip
```

**Command:**

```bash
bash scripts/make_data.sh ramps ~/datasets/ramps
```

**Output:** `data/ramps/`, with `train/`, `validation/` and `test/`.

**Notes:**

- Heights and masses: [`sources/vielemeyer/anthropometrics.csv`](../sources/vielemeyer/anthropometrics.csv), from the
  article's Table 1 (the C3D files do not include them). To use your own CSV, pass it as a second argument.
- Calibration as in the paper: Ref01 and Ref02 are calibrated on their trials in the lab frame, the other subjects
  on their ramp trials.
- Training set: 413 clips (0.22 h).

</details>

<details><summary><b>Level walking</b></summary>

**Before running:** download and extract the [release](https://doi.org/10.6084/m9.figshare.7734767) (0.4 GB):

```bash
curl -L --create-dirs -o ~/datasets/gait_speeds.zip https://ndownloader.figshare.com/files/22295019
unzip -q ~/datasets/gait_speeds.zip -d ~/datasets/moissenet2019
rm ~/datasets/gait_speeds.zip
```

**Command:**

```bash
bash scripts/make_data.sh moissenet ~/datasets/moissenet2019
```

**Output:** `data/moissenet2019/`, with `train/`, `validation/` and `test/`.

**Notes:**

- 50 subjects walking at five speeds. About a fifth of the trials, mostly the fastest ones, yield no clip of at least
  1.12 s.
- Training set: 702 clips (0.5 h).

</details>

<details><summary><b>KIT (AMASS)</b></summary>

**Before running:**

- register on [AMASS](https://amass.is.tue.mpg.de), download the SMPL+H files of KIT and extract them into
  `~/datasets/amass` (it then holds `KIT/`),
- register on [SMPL](https://smpl.is.tue.mpg.de) and put the neutral body model at
  `~/datasets/smpl/smpl/SMPL_NEUTRAL.pkl`,
- accept the conditions of
  [BioDynamicsLab-NJIT/myodyssey-kit-terrain-scenes](https://huggingface.co/datasets/BioDynamicsLab-NJIT/myodyssey-kit-terrain-scenes)
  and log in with `hf auth login`.

**Command:**

```bash
bash scripts/make_data.sh kit ~/datasets/amass ~/datasets/smpl
```

**Output:** `data/kit108/test/` (flat ground) and `data/kit_terrain/test/` (stairs and slopes).

**Notes:**

- Test only: all clips go into the test set.
- The stair and slope boxes are fitted to the terrain that [TERRA](https://github.com/amathislab/terra) reconstructed
  from the same motions. Because this table is derived from AMASS motion, it is distributed as a separate, gated
  Hugging Face dataset, which the script downloads.

</details>

<details><summary><b>The example dataset</b></summary>

**Before running:** run the Gait120, ramp walking and level walking recipes.

**Command:**

```bash
bash scripts/make_data.sh example
```

**Output:** `data/example/`, with `train/`, `val/` and `test/`, the same as the download in the [README](../README.md).

**Notes:**

- Built from the Gait120, ramp walking and level walking exports. In training, the level walking clips are played in
  the worlds that `env.terrain_envs` does not reserve for terrain clips (`configs/example.yaml`).
- The training set also holds the mirror image (`<clip>__mirror`) of every clip, reflected left to right, boxes and
  starting activations included. The validation and test sets are not mirrored.

</details>

<details><summary><b>The paper's training sets</b></summary>

**Before running:** run the BONES-SEED, Gait120 and ramp walking recipes.

**Command:**

```bash
bash scripts/make_data.sh paper
```

**Output:** `data/bones_terrain/`, with `train/` and `validation/`. The flat-ground stage trains on
`data/bones_flat/train/`.

**Notes:**

| Stage | Dataset | Made from | Clips | Hours |
| --- | --- | --- | --- | --- |
| flat ground | `data/bones_flat/train` | BONES-SEED flat ground | 107,248 | 174.6 |
| terrain | `data/bones_terrain/train` | the flat-ground training set, BONES-SEED boxes and seats, ramps and Gait120 with their mirror images | 116,219 | 183.0 |

- Mirror images (`<clip>__mirror`): the ramp and Gait120 clips reflected left to right, boxes and starting
  activations included. BONES-SEED is not mirrored here because the dataset already provides left-right mirrored
  takes (subjects `<actor>M`).
- The 8,971 terrain clips (8.4 h) are played in the first 1,024 worlds (`env.terrain_envs` in
  `configs/terrain.yaml`) and the flat-ground clips in the remaining worlds.

</details>
