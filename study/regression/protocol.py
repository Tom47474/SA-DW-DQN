"""Grouped interpolation benchmark. Only the final audit reads test labels."""

import json
import os
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
OUTPUT = Path(
    os.getenv(
        "RESULTS", BASE / ("external" if os.getenv("EXTERNAL") == "1" else "results")
    )
)
INPUT = Path(os.getenv("INPUTS", BASE.parent / "inputs"))
DATA = ["BPD3", "BPD4"] if os.getenv("EXTERNAL") == "1" else ["HFBTP", "BPD1", "BPD2"]
NAMES = [
    "LearningChain",
    "TabM",
    "ModernNCA",
    "xRFM",
    "CG-CLR",
    "RealMLP",
    "TabR",
    "MLP-PLR",
    "GRANDE",
]
SEEDS = [17, 29, 43]
TARGETS = ["latency", "throughput"]


def data(ds):
    raw = np.loadtxt(INPUT / (ds + ".csv"), delimiter=",", skiprows=1)
    rows = np.flatnonzero(np.isin(raw[:, 1], np.arange(10, 201, 10)))
    if ds == "HFBTP":
        rows = rows[raw[rows, 2] != 9]
        x, y = raw[rows, :3], raw[rows, 3:][:, ::-1]
    else:
        x, y = raw[rows, :2], raw[rows, 2:]
    keys, groups = np.unique(x, axis=0, return_inverse=True)
    shuffled = np.random.default_rng(2026).permutation(len(keys))
    tr, va, te = [
        np.flatnonzero(np.isin(groups, a))
        for a in np.split(shuffled, [int(0.7 * len(keys)), int(0.85 * len(keys))])
    ]
    assert len(tr) + len(va) + len(te) == len(x)
    return x, y, rows, tr, va, te


def save(ds, name, key, seed, valid, test, meta):
    p = OUTPUT / ds / name
    p.mkdir(exist_ok=True, parents=True)
    path = p / f"{key}_{seed}.npz"
    assert np.isfinite(valid).all() and np.isfinite(test).all()
    np.savez_compressed(
        path,
        valid=np.maximum(valid, 0),
        test=np.maximum(test, 0),
        meta=json.dumps(meta),
    )
