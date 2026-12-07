"""Evaluate a checkpoint: every clip once from its first frame, without early termination.

    python scripts/evaluate.py CHECKPOINT --data data/example/test --out results.json

Prints the success rates at 0.5 / 0.3 / 0.2 / 0.15 m, the tracking error (MPJPE, mm) and the mean excitation, and
writes them with per-clip results to --out. --group-by adds them per group of clips, the group read from each clip's
name by a regular expression. For the example dataset, per motion:

    python scripts/evaluate.py CHECKPOINT --data data/example/test --out results.json \\
        --group-by '_(C[1-5]|StairAscent|StairDescent|SlopeAscent|SlopeDescent|ramp)_'
"""

import argparse
import json
import os

from myodyssey.evaluation import evaluate, summarize_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--data", required=True, help="folder with motions.npz and spawn_activations.npz")
    parser.add_argument("--clips", help="text file with one clip name per line (default: every clip)")
    parser.add_argument("--envs", type=int, default=1024, help="clips simulated in parallel")
    parser.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--group-by", help="regular expression whose first group names a clip's group (see above)")
    args = parser.parse_args()
    clips = None
    if args.clips:
        with open(args.clips) as f:
            clips = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    result = evaluate(args.checkpoint, os.path.join(args.data, "motions.npz"),
                      os.path.join(args.data, "spawn_activations.npz"), clips=clips, n_envs=args.envs,
                      device=args.device, action_noise=args.action_noise, seed=args.seed)
    if args.group_by:
        result["groups"] = summarize_groups(result["per_clip"], args.group_by)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    if args.group_by:
        keys = [k for k in result["summary"] if k.startswith("success_")]
        print(f"{'group':14s} {'clips':>5s}  " + "  ".join(f"{k[8:]:>6s}" for k in keys) + "  MPJPE (mm)")
        for name, s in {**result["groups"], "all": result["summary"]}.items():
            values = "  ".join(f"{s[k]:6.1f}" for k in keys)
            print(f"{name:14s} {s['clips']:5d}  {values}  {s['mpjpe_mm']:10.1f}")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
