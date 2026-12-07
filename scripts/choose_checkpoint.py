"""Choose the checkpoint of a training run on a validation set, with the rule of auto_stop (the paper's).

    python scripts/choose_checkpoint.py runs/flat --data data/bones_flat/validation

Every checkpoint on the validation grid (`--every` policy updates) is evaluated with the deterministic policy and with
noise on its actions. The chosen one has the highest mean success among those within max(2, 2 SE) points of the best
of both (myodyssey.learning.auto_stop), the success at the run's auto_stop.threshold (or --threshold), by default its
training threshold. Writes <run-dir>/selection.json and the chosen policy to <run-dir>/policy.pt, and prints the
chosen checkpoint. Validations already in <run-dir>/validation/ are reused.
"""

import argparse
import os
import re

import torch
import yaml

from myodyssey.learning.auto_stop import AutoStop, AutoStopConfig
from myodyssey.learning.models import export_policy, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--data", required=True, help="validation folder with motions.npz and spawn_activations.npz")
    parser.add_argument("--every", type=int, default=500, help="policy updates between the validated checkpoints")
    parser.add_argument("--envs", type=int, default=512, help="clips simulated in parallel per validation")
    parser.add_argument("--parallel", type=int, default=2, help="validations at a time")
    parser.add_argument("--threshold", type=float, help="m, distance of the validation success (default: the run's "
                        "auto_stop.threshold, or else its training threshold)")
    args = parser.parse_args()
    with open(os.path.join(args.run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    folder = os.path.join(args.run_dir, "checkpoints")
    found = (re.fullmatch(r"model_(\d+)\.pt", f) for f in os.listdir(folder))
    checkpoints = {int(m.group(1)) - config["wm_warmup_updates"]: os.path.join(folder, m.group(0)) for m in found if m}
    threshold = args.threshold if args.threshold is not None else (config.get("auto_stop") or {}).get("threshold")
    auto = AutoStop(AutoStopConfig(enabled=True, motions=os.path.join(args.data, "motions.npz"),
                                   spawn_activations=os.path.join(args.data, "spawn_activations.npz"),
                                   every=args.every, eval_envs=args.envs, parallel=args.parallel, threshold=threshold),
                    args.run_dir, config["task"]["termination_distance"], config["checkpoint_every"])
    chosen = auto.finish(checkpoints)
    torch.save(export_policy(load_checkpoint(chosen, "cpu")), os.path.join(args.run_dir, "policy.pt"))
    print(chosen)


if __name__ == "__main__":
    main()
