"""Nested dataclass configurations, read from YAML files."""

from __future__ import annotations

import dataclasses
import types
import typing

import yaml


def from_dict(cls, data: dict):
    """Instance of dataclass `cls` from a nested dict; unknown keys are an error."""
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    assert not unknown, f"unknown {cls.__name__} settings: {sorted(unknown)}"
    kwargs = {}
    for name, value in data.items():
        kind = hints[name]
        if dataclasses.is_dataclass(kind):
            value = from_dict(kind, value or {})
        elif isinstance(value, list):
            value = tuple(value)
        elif isinstance(value, (int, str)) and not isinstance(value, bool) and float in _types(kind):
            value = float(value)  # YAML reads 1e-4 and 5e6 (no decimal point) as strings, and 1 as an int
        kwargs[name] = value
    return cls(**kwargs)


def _types(kind) -> tuple:
    """The types a type hint allows: (float, NoneType) for `float | None`, (float,) for `float`."""
    return typing.get_args(kind) if isinstance(kind, types.UnionType) or typing.get_origin(kind) is typing.Union \
        else (kind,)


def load_config(cls, path: str, overrides: dict | None = None):
    """Read a YAML file into dataclass `cls`, after applying dotted overrides such as {"learner.lr": 1e-4}."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    for key, value in (overrides or {}).items():
        node = data
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return from_dict(cls, data)
