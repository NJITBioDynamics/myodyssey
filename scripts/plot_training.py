"""Plot the training curves of a run, during training or after it.

    python scripts/plot_training.py runs/example          # writes runs/example/training.png

Top: success rate on the validation set at the distance auto_stop uses (auto_stop.threshold, by default the training
threshold task.termination_distance), at every validated checkpoint, with deterministic actions and with action noise
0.1 (the two conditions of auto_stop). Dashed lines: the learning-rate drop and the stop. The circle marks the
checkpoint of policy.pt. Bottom: fraction of the training episodes that fail (end before their clip does), from
train_log.jsonl.
"""

import argparse
import glob
import json
import os

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="image file (default: <run_dir>/training.png)")
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("plotting needs matplotlib: pip install matplotlib")

    run = args.run_dir
    with open(os.path.join(run, "config.yaml")) as f:
        config = yaml.safe_load(f)
    threshold = (config.get("auto_stop") or {}).get("threshold") or config["task"]["termination_distance"]
    key = f"success_{float(threshold):g}m"
    validation = {}  # policy updates -> {condition: success (%)}
    for path in glob.glob(os.path.join(run, "validation", "*_*.json")):
        updates, condition = os.path.basename(path)[:-5].split("_")
        with open(path) as f:
            validation.setdefault(int(updates), {})[condition] = json.load(f)[key]
    log = []
    if os.path.exists(os.path.join(run, "train_log.jsonl")):
        with open(os.path.join(run, "train_log.jsonl")) as f:
            log = [json.loads(line) for line in f if line.strip()]
    state = {}
    for name in ("auto_stop.json", "selection.json"):
        if os.path.exists(os.path.join(run, name)):
            with open(os.path.join(run, name)) as f:
                state.update(json.load(f))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for condition, label in (("det", "deterministic actions"), ("n01", "action noise 0.1")):
        points = sorted((u, r[condition]) for u, r in validation.items() if condition in r)
        if points:
            top.plot(*zip(*points), marker=".", label=label)
    for name, label in (("drop_updates", "learning-rate drop"), ("stop_updates", "stop")):
        if state.get(name) is not None:
            for ax in (top, bottom):
                ax.axvline(state[name], color="gray", linestyle="--", linewidth=1)
            top.text(state[name], 1.01, label, transform=top.get_xaxis_transform(), ha="center", fontsize=8)
    chosen = state.get("policy_updates")
    if chosen is not None and chosen in validation and "det" in validation[chosen]:
        top.plot(chosen, validation[chosen]["det"], "o", markersize=12, markerfacecolor="none", color="black",
                 label="checkpoint of policy.pt")
    top.set_ylabel(f"validation success at {key[8:-1]} m (%)")
    top.legend(loc="lower right")
    top.grid(alpha=0.3)
    rows = [r for r in log if r.get("policy_updates", 0) > 0]
    if rows:
        bottom.plot([r["policy_updates"] for r in rows], [r["failed_fraction"] for r in rows], linewidth=1)
    bottom.set_ylabel("failed training episodes (fraction)")
    bottom.set_xlabel("policy updates")
    bottom.grid(alpha=0.3)
    fig.tight_layout()
    out = args.out or os.path.join(run, "training.png")
    fig.savefig(out, dpi=150)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
