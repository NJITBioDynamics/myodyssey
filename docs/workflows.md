# Workflows

| Task | Section |
| --- | --- |
| Measure how well a policy tracks a dataset | [Evaluate a policy](#evaluate-a-policy) |
| Record muscle activity and videos of single clips | [Play clips](#play-clips) |
| Train on the example dataset or reproduce the paper | [Train](#train) |
| Use your own motion capture | [Your own motions](#your-own-motions) |

## Evaluate a policy

```bash
python scripts/evaluate.py checkpoints/myodyssey_policy.pt --data data/example/test --out results.json
```

This evaluates the released policy. For a policy you trained, give its `policy.pt` instead (`runs/example/policy.pt`
after step 4 of the README). Runs each clip of the dataset once, from its first frame to its end, with early
termination disabled. The actions are deterministic by default. `--action-noise 0.1` adds Gaussian noise with a standard deviation of 0.1 to them.

| Metric | Definition |
| --- | --- |
| success at 0.5 / 0.3 / 0.2 / 0.15 m | percentage of clips in which the mean distance of the 15 tracked bodies to the reference stays below the threshold in every frame |
| MPJPE | that distance averaged over the frames before the clip first fails at 0.3 m (all frames if it never fails) |
| excitation | mean muscle excitation |

- Output: the `--out` file, the summary and the result of every clip.
- `--group-by REGEX` adds the metrics per group of clips: the first group of the regular expression in each clip's
  name. For the example dataset, `--group-by '_(C[1-5]|StairAscent|StairDescent|SlopeAscent|SlopeDescent|ramp)_'`
  gives them per motion.

## Play clips

```bash
python scripts/play.py checkpoints/myodyssey_policy.pt --data data/example/test --list
python scripts/play.py checkpoints/myodyssey_policy.pt --data data/example/test \
    --clips 2015042_C3_04_c1 S064_StairAscent_T02_c1 Ref09_ramp_75_up_08_c1 --out runs/play --video
```

`--list` prints the clip names of a dataset. Each selected clip runs from its first frame to its end. `--viewer`
replays each clip in MuJoCo's interactive viewer, in a loop until its window is closed, then the next clip. It needs a
display. The camera follows the body and can be turned and zoomed with the mouse, the space bar pauses, and the
Control panel shows the muscle excitations of the policy.

| Output (`--out`) | Contents |
| --- | --- |
| `<clip>.npz` | at 100 Hz: states, muscle excitations, activations and forces, joint torques, ground reaction forces, tracking error |
| `<clip>.mp4` | with `--video`: muscles colored from gray (resting) to red (active). Renders headless (EGL) by default. On a desktop, set `MUJOCO_GL=glfw` |

Both scripts take either a full training checkpoint (560 MB) or a policy file (40 MB). A policy file is a released
policy, the `policy.pt` written at the end of a training run, or one exported from a checkpoint with
`scripts/export_policy.py`.

## Train

### The example dataset

```bash
python scripts/train.py configs/example.yaml --run-dir runs/example
```

- Early stopping (`auto_stop` in the config, as in the paper's stages): every 250 policy updates, a checkpoint is
  validated in the background on `data/example/val`, once with deterministic actions and once with action noise.
  When both success rates plateau, the learning rate is reduced. When they plateau again, training stops.
  The success rates are those at 0.15 m (`auto_stop.threshold`). The paper's stages use the training threshold
  (0.3 m), which nearly every clip of the example validation set passes, so that checkpoints no longer differ there.
- GPU memory: about 62 GB at peak, including validation. Evaluation and playback need about 3 GB.

| Output (`runs/example/`) | Contents |
| --- | --- |
| `policy.pt` | the policy of the best validated checkpoint (40 MB, the same format as the released policies) |
| `selection.json` | the validation results and the selected checkpoint |
| `checkpoints/` | a full checkpoint every 250 policy updates |
| `training.png` | the training curves, written by `python scripts/plot_training.py runs/example` (during training too) |

For GPUs with less than 64 GB, `configs/example_24gb.yaml` and `configs/example_16gb.yaml` run the same
training with smaller batches:

| | `configs/example.yaml` | `configs/example_24gb.yaml` | `configs/example_16gb.yaml` |
| --- | --- | --- | --- |
| parallel worlds (`env.n_envs`) | 4,096 | 2,048 | 1,024 |
| imagined rollouts per policy update (`learner.policy_batch`) | 4,096 | 1,024 | 512 |
| GPU memory, peak | about 62 GB | about 22 GB | about 13 GB |

### The paper's two stages

```bash
python scripts/train.py configs/flat.yaml --run-dir runs/flat
CK=$(python scripts/choose_checkpoint.py runs/flat --data data/bones_flat/validation | tail -1)
python scripts/train.py configs/terrain.yaml --run-dir runs/terrain --set init_checkpoint=$CK
```

| Stage | Config | Starts from | Adds |
| --- | --- | --- | --- |
| 1. Flat ground | `configs/flat.yaml` | scratch | |
| 2. Terrain | `configs/terrain.yaml` | the stage-1 checkpoint selected on the validation set (`scripts/choose_checkpoint.py`) | box terrain, heightmap input, perturbed references |

- About 11 h for both stages on one NVIDIA RTX PRO 6000.
- Stage 2 runs to its last iteration, and `runs/terrain/policy.pt` is the policy of its last checkpoint. The
  released `myodyssey.pt` is the checkpoint at 11,500 policy updates (`model_11600.pt`), chosen with the rule of
  `scripts/choose_checkpoint.py` on the mean success of the terrain and the flat validation sets
  (`data/bones_terrain/validation` and `data/bones_flat/validation`). `scripts/choose_checkpoint.py` itself takes one
  validation set.
- The training data is built from datasets you download yourself (see [Data](data.md)).

### Settings

- `--set key=value` overrides any setting, e.g. `--set seed=1`. A setting that a config file does not list takes the
  default of `TrainConfig` in `myodyssey/learning/trainer.py` or of the classes it holds. The defaults are the paper's
  values, except `fast` (below).
- Training runs on the first visible GPU. Select another one with `CUDA_VISIBLE_DEVICES`, e.g.
  `CUDA_VISIBLE_DEVICES=1 python scripts/train.py configs/example.yaml --run-dir runs/example`.
- To resume a run, run the same command again. Training continues from the newest checkpoint in the run directory.
- `fast: true` (the paper's setting) uses CUDA graphs and overlaps data collection with the updates. `fast: false`
  runs the plain training loop of `trainer.py`, which is easier to read and about 10% slower.
- `assets/geometry.pt` is the muscle-path surrogate fitted to this body model. After changing the body model, refit it
  (about 3 minutes):

```bash
python scripts/fit_geometry.py --motions data/bones_flat/train/motions.npz --out assets/geometry.pt
```

## Your own motions

Three steps: retarget and export the motion capture, prepare the datasets, fine-tune a released policy.

### 1. Retarget and export

```bash
source sources/mocap2myo.env      # the paper's processing: post-IK, repair, clips at 50 Hz
mocap2myo run --dataset my_study.toml --gpu --to repair
mocap2myo export motion exports/my_study --dataset my_study.toml
```

- Tool: [mocap-to-myofullbody](https://github.com/Fitz-Yuan/mocap-to-myofullbody). `mocap2myo init` creates the
  dataset profile `my_study.toml` for your study.
- Output: `exports/my_study/`, the clips that pass the quality checks.

Optional settings used for the paper's data:

| Setting | Where | Use |
| --- | --- | --- |
| `ik_chart_switch = true`, `ik_floor = "trial"` | dataset profile | for arm swings and for motion that starts off the floor |
| `ik_gpu_recover = true` | dataset profile | for use with `--gpu` |
| `M2M_REPAIR_LEG_SEPARATION=1` | environment | for stairs and slopes: keeps the legs apart on narrow steps |
| `M2M_SCENE_TABLE=<file>` | environment | for terrain: places your boxes under the feet ([format](../sources/README.md#scene-tables)) and the export writes them to `scenes.json` |

If your terrain motion was not retargeted with mocap-to-myofullbody, write `scenes.json` next to the export yourself.
Each box has `pos` (center, m), `size` (half sizes, m), `yaw` and `pitch` (rad):

```json
{"clips": {"<clip name>": {"boxes": [{"pos": [0.0, 1.2, 0.08], "size": [0.6, 0.3, 0.08], "yaw": 0.0, "pitch": 0.0}]}}}
```

### 2. Prepare the datasets

```bash
for split in train validation test; do
  python scripts/prepare_dataset.py data/my_study/$split exports/my_study \
      --splits my_splits.json --source my_study --split $split --workers 16
done
```

- `my_splits.json` names the subjects held out for validation and test. All other subjects are used for training:
  `{"my_study": {"validation": ["S01", "S02"], "test": ["S03", "S04"]}}`
- Output per set: `motions.npz` (the clips) and `spawn_activations.npz` (starting muscle activations from static
  optimization, about 1.5 s per minute of motion with 8 workers).
- One dataset can combine several export folders: list them all after the output folder.

### 3. Fine-tune a released policy

```bash
hf download BioDynamicsLab-NJIT/myodyssey-fullbody flat.pt --local-dir checkpoints
python scripts/train.py configs/finetune.yaml --run-dir runs/finetune
```

- `configs/finetune.yaml` starts from `checkpoints/flat.pt` and reads `data/my_study/train` and
  `data/my_study/validation`. Change the paths there or with `--set`.
- Stops automatically, as in the example training, and writes the policy that does best on your validation set to
  `runs/finetune/policy.pt`. As there, the success rates are those at 0.15 m (`auto_stop.threshold`): a released
  policy already succeeds at 0.3 m on nearly every clip, and the checkpoints no longer differ there.
- GPU memory: about 62 GB at peak, as in the example training. On a smaller GPU, turn off the CUDA graphs and use the
  batches of the smaller example configs: `--set fast=false --set env.n_envs=2048 --set learner.policy_batch=1024`
  (about 22 GB, for 24 GB GPUs) or `--set fast=false --set env.n_envs=1024 --set learner.policy_batch=512` (about
  13 GB, for 16 GB GPUs).
- Terrain motions: download `myodyssey.pt` the same way and start from it. Its policy observes a heightmap:
  `--set init_checkpoint=checkpoints/myodyssey.pt --set model.heightmap=true`. If the dataset mixes flat and terrain
  clips, also set `env.terrain_envs`, the number of worlds that play the terrain clips (fewer than `env.n_envs`, half
  of them in the example configs).
- To keep the motions the policy already tracks, train on a mix of the new and the old datasets (`--mirror` adds
  left-right mirrored copies of the datasets listed after it):

```bash
python scripts/mix_datasets.py data/mix data/my_flat data/my_stairs --mirror data/my_stairs
```
