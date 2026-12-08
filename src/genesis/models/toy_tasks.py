"""Deterministic tiny datasets for Phase 1 Microscope Mode validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToyTaskDataset:
    """In-memory deterministic dataset for inspecting micro-networks."""

    name: str
    task_type: str  # "binary" or "multiclass"
    inputs: np.ndarray
    targets: np.ndarray
    input_labels: list[str]
    output_labels: list[str]
    sample_labels: list[str]
    default_layers: list[int]


def _build_xor() -> ToyTaskDataset:
    inputs = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    targets = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float32)
    return ToyTaskDataset(
        name="xor",
        task_type="binary",
        inputs=inputs,
        targets=targets,
        input_labels=["x0", "x1"],
        output_labels=["xor_logit"],
        sample_labels=["[0, 0] -> 0", "[0, 1] -> 1", "[1, 0] -> 1", "[1, 1] -> 0"],
        default_layers=[2, 4, 1],
    )


def _build_circle() -> ToyTaskDataset:
    """16 deterministic 2D coordinates classified as inside/outside radius 0.72."""
    coords: list[list[float]] = []
    labels: list[list[float]] = []
    names: list[str] = []
    grid = [-0.9, -0.3, 0.3, 0.9]
    for x in grid:
        for y in grid:
            inside = 1.0 if (x * x + y * y) <= 0.52 else 0.0
            coords.append([x, y])
            labels.append([inside])
            names.append(f"({x:+.1f}, {y:+.1f}) -> {int(inside)}")
    return ToyTaskDataset(
        name="circle",
        task_type="binary",
        inputs=np.array(coords, dtype=np.float32),
        targets=np.array(labels, dtype=np.float32),
        input_labels=["coord_x", "coord_y"],
        output_labels=["inside_logit"],
        sample_labels=names,
        default_layers=[2, 6, 1],
    )


def _build_bigram() -> ToyTaskDataset:
    """Next-character prediction over the deterministic sequence 'ababacaba.'."""
    text = "ababacaba."
    vocab = sorted(set(text))  # ['.', 'a', 'b', 'c']
    char_to_id = {ch: idx for idx, ch in enumerate(vocab)}
    v = len(vocab)

    xs: list[np.ndarray] = []
    ys: list[int] = []
    sample_labels: list[str] = []
    for cur, nxt in zip(text[:-1], text[1:]):
        vec = np.zeros((v,), dtype=np.float32)
        vec[char_to_id[cur]] = 1.0
        xs.append(vec)
        ys.append(char_to_id[nxt])
        sample_labels.append(f"'{cur}' -> '{nxt}'")

    return ToyTaskDataset(
        name="bigram",
        task_type="multiclass",
        inputs=np.stack(xs, axis=0),
        targets=np.array(ys, dtype=np.int64),
        input_labels=[f"in:{ch}" for ch in vocab],
        output_labels=[f"next:{ch}" for ch in vocab],
        sample_labels=sample_labels,
        default_layers=[v, 6, v],
    )


def build_toy_task(name: str) -> ToyTaskDataset:
    """Return one of the built-in Phase 1 deterministic tasks."""
    key = name.strip().lower()
    if key == "xor":
        return _build_xor()
    if key == "circle":
        return _build_circle()
    if key == "bigram":
        return _build_bigram()
    raise ValueError(f"Unknown toy task {name!r}; expected one of: xor, circle, bigram")
