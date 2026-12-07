"""Train the generalist.

    python scripts/train.py configs/flat.yaml --run-dir runs/flat
    python scripts/train.py configs/terrain.yaml --run-dir runs/terrain \\
        --set init_checkpoint=runs/flat/checkpoints/model_<chosen>.pt

Settings not in the config file take the defaults of myodyssey.learning.trainer.TrainConfig and the classes it holds
(the paper's values, except `fast`, which the paper's configs turn on). --set key=value overrides any setting, e.g.
--set seed=1 --set learner.lr=1e-4. Writes full checkpoints to <run-dir>/checkpoints/ and, at the end, the policy to
<run-dir>/policy.pt (with auto_stop that of the chosen checkpoint, otherwise that of the last one). A run directory
that already holds checkpoints is resumed from the newest one. Trains on the first visible GPU: select another one
with CUDA_VISIBLE_DEVICES.
"""

import argparse
import dataclasses
import os

import yaml

from myodyssey.config import load_config
from myodyssey.learning.fast_trainer import FastTrainer
from myodyssey.learning.trainer import TrainConfig, Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    config = load_config(TrainConfig, args.config, overrides)
    os.makedirs(args.run_dir, exist_ok=True)
    with open(os.path.join(args.run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(dataclasses.asdict(config), f, sort_keys=False)
    (FastTrainer if config.fast else Trainer)(config, args.run_dir).train()


if __name__ == "__main__":
    main()
