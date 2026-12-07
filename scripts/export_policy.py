"""Export the policy of a training checkpoint: about 40 MB instead of about 560 MB.

    python scripts/export_policy.py runs/terrain/checkpoints/model_11600.pt checkpoints/myodyssey_policy.pt

The exported file holds the policy, its observation normalizer, the muscle-path surrogate and the model and task
settings: everything scripts/evaluate.py needs. Continuing training needs the full checkpoint.
"""

import argparse

import torch

from myodyssey.learning.models import export_policy, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    args = parser.parse_args()
    torch.save(export_policy(load_checkpoint(args.checkpoint, "cpu")), args.out)
    print("written", args.out)


if __name__ == "__main__":
    main()
