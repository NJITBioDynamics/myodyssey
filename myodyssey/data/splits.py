"""Training, validation and test splits by subject.

A split file (docs/splits.json holds the paper's) names for each data source the subjects held out for validation
(choosing the checkpoint) and for test (the reported results), and optionally subjects left out of every split:

    {"<source>": {"validation": [...], "test": [...], "excluded": [...]}}

The training split is every other subject of the source. Splitting by subject keeps all clips of a person, every
segment of every take and the mirrored takes, in one split.
"""

from __future__ import annotations

import json

import numpy as np

SPLITS = ("train", "validation", "test")


def in_split(subjects: np.ndarray, split_file: str, sources: list[str], split: str) -> np.ndarray:
    """Which clips belong to one split of the named sources of a split file.

    With several sources their lists are united, so their subject names must not collide.

    Args:
        subjects: [C] the subject of each clip.
        split_file: the split file (module docstring).
        sources: data sources of the split file.
        split: one of SPLITS.

    Returns:
        [C] bool, the clips of the split.
    """
    assert split in SPLITS, f"unknown split {split}, expected one of {SPLITS}"
    with open(split_file) as f:
        table = json.load(f)
    held = {"validation": set(), "test": set(), "excluded": set()}
    for source in sources:
        if source not in table:
            raise KeyError(f"{split_file} has no source {source}")
        for key in held:
            held[key] |= set(table[source].get(key, []))
    if split == "train":
        return ~np.isin(subjects, sorted(held["validation"] | held["test"] | held["excluded"]))
    return np.isin(subjects, sorted(held[split]))
