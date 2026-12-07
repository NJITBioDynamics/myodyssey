"""Turn retargeted motion into a training dataset (myodyssey.data.dataset).

    source sources/mocap2myo.env
    mocap2myo export motion exports/my_study --dataset my_study.toml
    python scripts/prepare_dataset.py data/my_study exports/my_study --workers 16

    python scripts/prepare_dataset.py data/gait120/train exports/gait120/* \\
        --splits docs/splits.json --source gait120 --split train

Each input folder is a motion export of mocap-to-myofullbody at the training frame rate (myodyssey.data.export).
With --split the dataset holds the clips of the subjects in that split of the named source(s) of the split file
(myodyssey.data.splits), else every clip. Writes OUT/motions.npz and OUT/spawn_activations.npz.
"""

import argparse

from myodyssey.data.dataset import body_joints, select, spawn_activations, write_motions
from myodyssey.data.export import Export
from myodyssey.data.splits import SPLITS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--split", choices=SPLITS, help="keep the subjects of this split (needs --splits, --source)")
    parser.add_argument("--splits", help="split file, e.g. docs/splits.json")
    parser.add_argument("--source", nargs="+", default=[], help="data source(s) of the split file")
    parser.add_argument("--spawn-every", type=float, default=1.0, help="seconds between solved start frames")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.split and not (args.splits and args.source):
        parser.error("--split needs --splits and --source")

    joints = body_joints()
    exports = [Export(folder, joints) for folder in args.exports]
    clips = [select(e, args.splits, args.source, args.split) for e in exports]
    for folder, e, c in zip(args.exports, exports, clips):
        print(f"{folder}: {len(c)} of {len(e.clip_names)} clips")
    if args.split and not any(len(c) for c in clips):  # a subset of a source can lack this split's subjects
        print(f"{args.out}: no clip of the {args.split} split, nothing written")
        return
    hours = sum(e.clip_frames[c].sum() / e.fps for e, c in zip(exports, clips)) / 3600
    write_motions(args.out, exports, clips)
    print(f"{sum(len(c) for c in clips)} clips, {hours:.2f} h, solving the starting activations")
    spawn_activations(args.out, args.workers, args.spawn_every)
    print("written to", args.out)


if __name__ == "__main__":
    main()
