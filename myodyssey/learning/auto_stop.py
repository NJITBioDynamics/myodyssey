"""Automatic learning-rate drop, stop and checkpoint choice from validation, as in the paper's training stages.

Every `every` policy updates the run saves a checkpoint and validates it in a background process on the validation
clips: the success at `threshold` (by default the training threshold) with the deterministic policy (det) and with
Gaussian noise of 0.1 on its actions (n01). A metric has reached a plateau when the median of its last `median_of`
values is at most `gain` points above the best such median at least `window` policy updates earlier (from
`min_points` values and `min_updates` policy updates on). When both metrics plateau at the starting learning rate,
the learning rate drops by `TrainConfig.lr_drop_factor`. When both plateau again after the drop, the run stops. The
policy written at the end (`policy.pt`) is that of the validated checkpoint with the highest mean of det and n01
among those within max(2, 2 SE) points of the best det and of the best n01 (ties: the lower mean excitation).

The training log prints every finished validation: both metrics and whether each has reached a plateau.

Files in the run directory: validation/<policy updates>_{det,n01}.json (the evaluation summaries), auto_stop.json
(the policy update of the drop and of the stop) and selection.json (the chosen checkpoint).
"""

from __future__ import annotations

import glob
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass

from myodyssey.evaluation import THRESHOLDS

CONDITIONS = (("det", 0.0), ("n01", 0.1))  # validation conditions: name, action noise

_EVALUATE = """
import json, os, sys
import numpy as np
from myodyssey.evaluation import evaluate
checkpoint, motions, spawn, n_envs, out = sys.argv[1:6]
n_envs = min(int(n_envs), len(np.load(motions, allow_pickle=True)["clip_names"]))
for name, noise in {conditions}:
    summary = evaluate(checkpoint, motions, spawn, n_envs=n_envs, action_noise=noise)["summary"]
    with open(f"{{out}}_{{name}}.json.tmp", "w") as f:
        json.dump(summary, f)
    os.replace(f"{{out}}_{{name}}.json.tmp", f"{{out}}_{{name}}.json")
""".format(conditions=CONDITIONS)


@dataclass
class AutoStopConfig:
    enabled: bool = False
    motions: str = ""  # motion file of the validation clips
    spawn_activations: str = ""  # their starting activations
    every: int = 500  # policy updates between validations (a multiple of TrainConfig.checkpoint_every)
    median_of: int = 4
    min_points: int = 8
    min_updates: int = 2000
    window: int = 2000  # policy updates
    gain: float = 1.0  # percentage points
    # m, distance of the validation success (one of myodyssey.evaluation.THRESHOLDS), or None for the training
    # threshold (task.termination_distance). A smaller one for validation sets on which nearly every clip succeeds at
    # the training threshold, where the success there no longer tells checkpoints apart.
    threshold: float | None = None
    eval_envs: int = 512  # worlds of a validation run at most
    parallel: int = 2  # validation processes at a time


def plateau(points: list[tuple[int, float]], config: AutoStopConfig) -> bool:
    """Whether a metric has reached a plateau. `points`: (policy updates, value), sorted by policy updates."""
    if len(points) < config.min_points or points[-1][0] < config.min_updates:
        return False
    k = config.median_of

    def median_at(updates: int) -> float | None:
        values = [v for u, v in points if u <= updates][-k:]
        return statistics.median(values) if len(values) == k else None

    now = median_at(points[-1][0])
    earlier = [m for m in (median_at(u) for u, _ in points if u <= points[-1][0] - config.window) if m is not None]
    return now is not None and bool(earlier) and now - max(earlier) <= config.gain


def select(results: dict[int, dict[str, dict]], key: str) -> int:
    """The policy updates of the chosen checkpoint. `results`: {policy updates: {"det": summary, "n01": summary}}."""
    best, tolerance = {}, {}
    for name, _ in CONDITIONS:
        values = [r[name][key] for r in results.values()]
        best[name] = max(values)
        n = next(iter(results.values()))[name]["clips"]
        se = 100 * math.sqrt(best[name] / 100 * (1 - best[name] / 100) / n)
        tolerance[name] = max(2.0, 2 * se)
    eligible = [u for u, r in results.items()
                if all(r[name][key] >= best[name] - tolerance[name] for name, _ in CONDITIONS)]
    return max(eligible, key=lambda u: (statistics.mean(results[u][name][key] for name, _ in CONDITIONS),
                                        -statistics.mean(results[u][name]["excitation"] for name, _ in CONDITIONS)))


class AutoStop:
    """The validation runs and the decisions of one training run (see the module docstring)."""

    def __init__(self, config: AutoStopConfig, run_dir: str, threshold: float, checkpoint_every: int):
        assert config.motions and config.spawn_activations, "auto_stop needs validation clips"
        assert config.every % checkpoint_every == 0, "auto_stop.every must be a multiple of checkpoint_every"
        self.config = config
        self.dir = os.path.join(run_dir, "validation")
        os.makedirs(self.dir, exist_ok=True)
        self.state_path = os.path.join(run_dir, "auto_stop.json")
        self.selection_path = os.path.join(run_dir, "selection.json")
        if config.threshold is not None:
            assert config.threshold in THRESHOLDS, f"auto_stop.threshold must be one of {THRESHOLDS}"
            threshold = config.threshold
        self.threshold = threshold
        self.key = f"success_{threshold:g}m"
        self.state = {"drop_updates": None, "stop_updates": None}
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                self.state = json.load(f)
        self.checkpoints: dict[int, str] = {}
        self.queue: list[int] = []
        self.jobs: dict[int, subprocess.Popen] = {}
        self.reported = set(self.results())  # validations printed already (or before a resume)

    @property
    def dropped(self) -> bool:
        return self.state["drop_updates"] is not None

    def submit(self, policy_updates: int, checkpoint: str) -> None:
        """Validate this checkpoint in the background if it is on the validation grid and not validated yet."""
        if (policy_updates % self.config.every or policy_updates in self.results() or policy_updates in self.jobs
                or policy_updates in self.queue):
            return
        self.checkpoints[policy_updates] = checkpoint
        self.queue.append(policy_updates)
        self._launch()

    def _reap(self) -> None:
        for updates, job in list(self.jobs.items()):
            if job.poll() is not None:
                assert job.returncode == 0, f"validation of {self.checkpoints[updates]} failed, see {self.dir}"
                del self.jobs[updates]
        self._launch()

    def _report(self) -> None:
        """Print the validations completed since the last call, and which metrics had reached a plateau with each."""
        results = self.results()
        after = self.state["drop_updates"] if self.dropped else -1
        for updates in sorted(set(results) - self.reported):
            self.reported.add(updates)
            values, plateaus = [], []
            for name, _ in CONDITIONS:
                values.append(f"{name} {results[updates][name][self.key]:.1f}")
                points = [(u, r[name][self.key]) for u, r in results.items() if after < u <= updates]
                plateaus.append(f"{name} {'yes' if plateau(points, self.config) else 'no'}")
            line = (f"auto_stop: validation at {updates} policy updates, success at {self.threshold:g} m: "
                    + ", ".join(values))
            if self.state["stop_updates"] is None:
                then = "the run stops" if self.dropped else "the learning rate drops"
                line += f". Plateau: {', '.join(plateaus)} ({then} when both are)"
            print(line, flush=True)

    def _launch(self) -> None:
        c = self.config
        while self.queue and len(self.jobs) < c.parallel:
            updates = self.queue.pop(0)
            out = os.path.join(self.dir, str(updates))
            with open(out + ".log", "w") as log:
                self.jobs[updates] = subprocess.Popen(
                    [sys.executable, "-c", _EVALUATE, self.checkpoints[updates], c.motions, c.spawn_activations,
                     str(c.eval_envs), out], stdout=log, stderr=subprocess.STDOUT)

    def results(self) -> dict[int, dict[str, dict]]:
        """Every complete validation: {policy updates: {"det": summary, "n01": summary}}."""
        out = {}
        for path in glob.glob(os.path.join(self.dir, "*_det.json")):
            updates = int(os.path.basename(path).split("_")[0])
            other = os.path.join(self.dir, f"{updates}_n01.json")
            if os.path.exists(other):
                out[updates] = {name: json.load(open(os.path.join(self.dir, f"{updates}_{name}.json")))
                                for name, _ in CONDITIONS}
        return dict(sorted(out.items()))

    def poll(self, policy_updates: int) -> str | None:
        """Reap finished validations and decide, at this policy update: "drop", "stop" or None."""
        self._reap()
        self._report()
        if self.state["stop_updates"] is not None:
            return "stop"
        results = self.results()
        after = self.state["drop_updates"] if self.dropped else -1
        points = {name: [(u, r[name][self.key]) for u, r in results.items() if u > after]
                  for name, _ in CONDITIONS}
        if not all(plateau(p, self.config) for p in points.values()):
            return None
        decision = "stop" if self.dropped else "drop"
        self.state["stop_updates" if self.dropped else "drop_updates"] = policy_updates
        with open(self.state_path, "w") as f:
            json.dump(self.state, f)
        print(f"auto_stop: both validation metrics reached a plateau -> {decision} at {policy_updates} policy updates",
              flush=True)
        return decision

    def finish(self, checkpoint_of: dict[int, str]) -> str:
        """Wait for the validations, choose a checkpoint, write selection.json and return the checkpoint's path.
        `checkpoint_of`: {policy updates: checkpoint path} of the saved checkpoints."""
        for updates, path in sorted(checkpoint_of.items()):
            self.submit(updates, path)
        while self.jobs or self.queue:
            time.sleep(2)
            self._reap()
            self._report()
        results = self.results()
        chosen = select(results, self.key)
        with open(self.selection_path, "w") as f:
            json.dump({"policy_updates": chosen, "checkpoint": checkpoint_of[chosen], "metric": self.key,
                       "validation": {u: {name: r[name][self.key] for name, _ in CONDITIONS}
                                      for u, r in results.items()},
                       **self.state}, f, indent=1)
        print(f"auto_stop: chose the checkpoint at {chosen} policy updates ({checkpoint_of[chosen]})", flush=True)
        return checkpoint_of[chosen]
