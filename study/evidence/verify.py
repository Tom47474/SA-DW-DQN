"""Numerical consistency tests for supplemental records, no training."""

import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
old = root.parent / "control/refine/results"


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def load(path):
    return {(x["dataset"], x["method"]): x for x in read(path)}


a = load(root / "totals.csv")
b = load(old / "summary.csv")
for k, x in a.items():
    j = float(x["J"])
    assert abs(float(x["TPS"]) / 400 - float(x["L"]) / 2 - j) < 1e-12
    if k in b:
        for label in ("J", "L", "TPS"):
            assert abs(float(b[k][label]) - float(x[label])) < 1e-12
    else:
        assert k[1] in ("eta16", "eta20", "NoPrior4")
        with np.load(root / (k[0] + ".npz")) as f:
            actions = f[k[1]].astype(int)
            assert actions.shape[0] == 3 and actions.min() >= 0 and actions.max() <= 19
            assert abs(np.diff(actions, axis=-1)).max() <= 1
for k, row in load(root / "paired.csv").items():
    blocks = [
        float(r["J"])
        for r in read(root / "shape.csv")
        if (r["dataset"], r["method"]) == k
    ]
    assert len(blocks) == 4 and abs(np.mean(blocks) - float(a[k]["J"])) < 1e-12
    assert (
        abs(
            float(row["difference"])
            + float(a[k]["J"])
            - float(a[k[0], "SA-DW-DQN"]["J"])
        )
        < 1e-12
    )
for row in read(root / "weights.csv"):
    assert np.isfinite(float(row["r"]))
assert len(read(root / "validation.csv")) == 15
assert len(read(root / "gates/validation.csv")) == 36
assert len(read(root / "latency_validation.csv")) == 21
print(len(a), "policy rows OK")
