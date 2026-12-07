# Myodyssey

**A muscle-driven motion generalist trained through a differentiable musculoskeletal world model.**

[![arXiv](https://img.shields.io/badge/arXiv-2611.40448-b31b1b.svg)](https://arxiv.org/abs/2611.40448)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://fitz-yuan.github.io/Myodyssey/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

<p align="center"><img src="assets/boat.gif" width="800" alt="A ship's crew of simulated bodies, all driven by one policy"><br>
Motion Data by Bones Studio (https://bones.studio/).</p>

One policy drives the 354 muscles of the full-body MyoFullBody model to track human motion on flat ground and on
terrain. It is trained by backpropagation through a world model that computes the muscles analytically and learns
only the skeletal and contact dynamics.

## Gallery

The released policies in simulation. Motion Data by Bones Studio (https://bones.studio/).

<table>
  <tr>
    <td align="center"><img src="assets/gallery/dance.gif" width="160" alt="Dance"><br>Dance</td>
    <td align="center"><img src="assets/gallery/jog.gif" width="160" alt="Jog"><br>Jog</td>
    <td align="center"><img src="assets/gallery/stairs.gif" width="160" alt="Stairs"><br>Stairs</td>
    <td align="center"><img src="assets/gallery/jump_off_box.gif" width="160" alt="Jump off a box"><br>Jump off a box</td>
    <td align="center"><img src="assets/gallery/sit_down.gif" width="160" alt="Sit down"><br>Sit down</td>
  </tr>
</table>

## Getting Started

### A. Try the released policy

#### 1. Install

Requires Linux and an NVIDIA GPU (see [GPU memory](#gpu-memory)). Installs the package and its dependencies
(PyTorch, MuJoCo, MuJoCo Warp, the MyoFullBody model) in a new environment with Python 3.11.

```bash
git clone https://github.com/NJITBioDynamics/myodyssey
cd myodyssey
```

Then create the environment with the tool you prefer:

<details open>
<summary><b>conda</b></summary>

```bash
conda create -n myodyssey python=3.11 -y
conda activate myodyssey
pip install -e .
```

</details>

<details>
<summary><b>uv</b></summary>

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

</details>

<details>
<summary><b>venv</b> (needs Python 3.11 or newer on your system)</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

</details>

#### 2. Download the released policy and the example dataset

```bash
hf download BioDynamicsLab-NJIT/myodyssey-fullbody myodyssey_policy.pt --local-dir checkpoints
hf download BioDynamicsLab-NJIT/myodyssey-example-retargeted --repo-type dataset --local-dir data/example
```

| Downloaded to | Contents | Used in |
| --- | --- | --- |
| `checkpoints/myodyssey_policy.pt` | the released policy of the paper, for flat ground and terrain (40 MB) | step 3 |
| `data/example/train/` | training set, with mirror images | [training](#b-train-your-own-policy) |
| `data/example/val/` | validation set | [training](#b-train-your-own-policy): early stopping, checkpoint selection |
| `data/example/test/` | test set: held-out subjects | step 3, testing |

The example dataset (550 MB): 2.3 h of level walking (Schreiber & Moissenet) and of walking on stairs, slopes and
ramps (Gait120, Vielemeyer et al.), retargeted to MyoFullBody and split by subject. The training set also holds the
left-right mirror image of every clip: 1.9 h of motion, 3.9 h with the mirror images. Each set holds `motions.npz`
(the reference clips) and `spawn_activations.npz` (their starting muscle activations).

#### 3. Run the released policy

Runs the released policy from step 2 in the simulator on clips of the test set and records the result. The body starts
from each clip's first pose. At every step (100 Hz) the policy sets the excitations of the 354 muscles to follow the
clip.

```bash
python scripts/play.py checkpoints/myodyssey_policy.pt --data data/example/test --list    # every clip name
python scripts/play.py checkpoints/myodyssey_policy.pt --data data/example/test \
    --clips 2015042_C3_04_c1 S064_StairAscent_T02_c1 --video
```

The test set has 373 clips. `--list` prints all their names, and `--clips` takes any of them. Each name encodes the
motion: `<subject>_C1_` to `_C5_` is level walking from slow to fast, `_StairAscent_`, `_StairDescent_`,
`_SlopeAscent_` and `_SlopeDescent_` are stairs and slopes, `_ramp_` is a ramp. Some to try:

| Motion | Clips |
| --- | --- |
| level walking: slow, normal, fast | `2015035_C1_05_c1`, `2015042_C3_04_c1`, `2015035_C5_03_c1` |
| stairs: up, down | `S064_StairAscent_T02_c1`, `S064_StairDescent_T03_c1` |
| slope: up, down | `S026_SlopeAscent_T01_c1`, `S085_SlopeDescent_T03_c1` |
| ramp: up, down | `Ref09_ramp_75_up_08_c1`, `Ref09_ramp_75_down_19_c1` |

| Written to `runs/play/` | Contents |
| --- | --- |
| `<clip>.mp4` | video, muscles colored by activation (gray: resting, red: active) |
| `<clip>.npz` | per frame: muscle activations and forces, joint torques, ground reaction forces, tracking error |

On a computer with a display, `--viewer` replays each clip in MuJoCo's interactive viewer.

To check your installation, evaluate the released policy on the whole test set (the metrics are explained in step 5):

```bash
python scripts/evaluate.py checkpoints/myodyssey_policy.pt --data data/example/test --out released.json
```

It should give success rates of 100% at 0.5 m and about 97.9% at 0.15 m, and an MPJPE of about 44.5 mm. The
simulation on the GPU is not exactly deterministic, so a clip or two can differ between runs.

### B. Train your own policy

Trains a policy on the example dataset from step 2. This is a small example of the training, not the paper's model:
the paper trains on about 180 h of motion, mostly BONES-SEED, which cannot be redistributed. The released policies are
the paper's models. To train them yourself, see [The paper's training](docs/workflows.md#the-papers-two-stages).

#### 4. Train a new policy

Trains a policy from scratch on the training set of the example dataset.

```bash
python scripts/train.py configs/example.yaml --run-dir runs/example
```

- Early stopping on the validation set, as in the paper: every 250 policy updates a checkpoint is validated. When the
  validation success rate first plateaus, the learning rate is multiplied by 0.3. When it plateaus again, training
  stops. The success rate here is the one at 0.15 m (the paper: 0.3 m), because nearly every validation clip succeeds
  at 0.3 m and the checkpoints no longer differ there.
- Output: `runs/example/policy.pt` (the policy of the best validated checkpoint) and `runs/example/checkpoints/` (all
  checkpoints).
- Needs about 62 GB of GPU memory. On a GPU with less, use `configs/example_24gb.yaml` (24 GB or more) or
  `configs/example_16gb.yaml` (16 GB or more) instead: the same training with smaller batches, with the same results
  in our runs ([GPU memory](#gpu-memory)).
- Progress: the training log prints every validation, its success rates and whether they have plateaued. Training
  curves, during training or after it: `python scripts/plot_training.py runs/example` writes
  `runs/example/training.png`, the validation success rate over the policy updates with the learning-rate drop, the
  stop and the chosen checkpoint.

#### 5. Test the new policy on the test set

Evaluates the policy on every clip of the held-out test set, one rollout per clip from its first frame.

```bash
python scripts/evaluate.py runs/example/policy.pt --data data/example/test --out results.json \
    --group-by '_(C[1-5]|StairAscent|StairDescent|SlopeAscent|SlopeDescent|ramp)_'
```

- Metrics: success rate at 0.5, 0.3, 0.2 and 0.15 m (percentage of clips in which the mean position error of the 15
  tracked bodies stays below the threshold in every frame) and MPJPE.
- Output: the metrics per motion (`--group-by` reads the motion from each clip's name) and for all clips, and
  `results.json` with them and the result of every clip.
- In our runs, the policies trained with the example configs reached 97.6–98.9% at 0.15 m (the released policy:
  97.9%).

## Next Steps

- **Your own motions**: retarget them with [mocap-to-myofullbody](https://github.com/Fitz-Yuan/mocap-to-myofullbody)
  and fine-tune a released policy ([Workflows](docs/workflows.md#your-own-motions)).
- **The paper's training**: two stages, about 11 h on one RTX PRO 6000
  ([Workflows](docs/workflows.md#the-papers-two-stages)), on data you download and process yourself
  ([Data](docs/data.md)).

<p align="center"><img src="assets/paper_training_data.gif" width="640" alt="182 hours of human motion"><br>
Motion Data by Bones Studio (https://bones.studio/).</p>

## Checkpoints and Data

| | Hugging Face |
| --- | --- |
| Policies and training checkpoints | [BioDynamicsLab-NJIT/myodyssey-fullbody](https://huggingface.co/BioDynamicsLab-NJIT/myodyssey-fullbody) |
| Example dataset | [BioDynamicsLab-NJIT/myodyssey-example-retargeted](https://huggingface.co/datasets/BioDynamicsLab-NJIT/myodyssey-example-retargeted) |
| Boxes of the KIT stair and slope test clips (gated, AMASS-based conditions) | [BioDynamicsLab-NJIT/myodyssey-kit-terrain-scenes](https://huggingface.co/datasets/BioDynamicsLab-NJIT/myodyssey-kit-terrain-scenes) |

The paper trains in two stages, flat ground and then terrain. Each stage comes as a policy file and as a full
training checkpoint.

| File | Holds | Use it to |
| --- | --- | --- |
| `flat_policy.pt` | the flat-ground policy (40 MB) | run and evaluate (`play.py`, `evaluate.py`) |
| `myodyssey_policy.pt` | the policy after both stages, for flat ground and terrain (40 MB) | run and evaluate |
| `flat.pt`, `myodyssey.pt` | the same two policies plus the world model, the critic and the optimizer states (560 MB each) | continue training, or fine-tune on your own motions |

The policies track everyday motion on flat ground well, and on terrain they handle the stairs, ramps, seats and narrow
boxes seen in training.

## GPU Memory

| Task | GPU memory (peak, measured) |
| --- | --- |
| Run or evaluate a policy | about 3 GB |
| Train with `configs/example.yaml` | about 62 GB |
| Train with `configs/example_24gb.yaml` | about 22 GB (fits a 24 GB GPU) |
| Train with `configs/example_16gb.yaml` | about 13 GB (fits a 16 GB GPU) |
| Fine-tune with `configs/finetune.yaml` | about 62 GB, or 22 or 13 GB with smaller batches ([Workflows](docs/workflows.md#3-fine-tune-a-released-policy)) |

## Citation

```bibtex
@article{yuan2026myodyssey,
  title   = {Myodyssey: A Muscle-Driven Motion Generalist Trained through a Differentiable Musculoskeletal World Model},
  author  = {Yuan, Yifei and Zhou, Xianlian},
  journal = {arXiv preprint arXiv:2611.40448},
  year    = {2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). Checkpoints and datasets may be licensed separately:

- Released policies: trained on BONES-SEED. Motion Data by Bones Studio (https://bones.studio/).
- Example dataset: the gait dataset of Schreiber & Moissenet (2019), Gait120 (Boo et al., 2025) and the ramp dataset of
  Vielemeyer et al. (2026), all CC BY 4.0.

## Acknowledgments

Simulation with [MuJoCo](https://github.com/google-deepmind/mujoco) and
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), learning with [PyTorch](https://pytorch.org). The
MyoFullBody model derives from [MyoSuite](https://github.com/MyoHub/myosuite) and is installed through
[musclemimic-models](https://pypi.org/project/musclemimic-models/) (Apache-2.0).
