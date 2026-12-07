"""Join prepared datasets into one training set, optionally with mirror images of their clips
(myodyssey.data.dataset.mix).

    python scripts/mix_datasets.py data/bones_terrain/train data/bones_flat/train data/bones_boxes/train \\
        data/bones_seats/train data/ramps/train data/gait120/train --mirror data/ramps/train data/gait120/train
"""

import argparse

from myodyssey.data.dataset import mix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("datasets", nargs="+", help="dataset folders (motions.npz, spawn_activations.npz)")
    parser.add_argument("--mirror", nargs="+", default=[], help="datasets (of the inputs) to add mirrored")
    args = parser.parse_args()
    mix(args.out, args.datasets, args.mirror)
    print("written to", args.out)


if __name__ == "__main__":
    main()
