"""Descriptive breakdown using only past records to mark idle windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit import BASE, STUDY, write


def segments(root):
    # Historical NASA analysis uses the archived model order.
    models = [r["name"] for r in json.loads((STUDY / "rows.json").read_text())[:9]] + ["CFAD"]
    x = np.loadtxt(
        STUDY / "inputs" / "NASA_5min.csv", delimiter=",", skiprows=1, usecols=4
    )
    hist = np.lib.stride_tricks.sliding_window_view(x[-1728 - 3 :], 3)[:1723]
    idle = (hist == 0).all(1)
    result = []
    for name, mask in [("idle", idle), ("other", ~idle)]:
        for model in models:
            errors = []
            for seed in (17, 29, 43):
                path = (
                    root / "test" / f"NASA_{seed}.npz"
                    if model == "CFAD"
                    else STUDY / "outputs" / f"ts_{model}_NASA_{seed}.npz"
                )
                with np.load(path) as f:
                    y, p = f["arr"]
                e = (p - y)[mask] / np.ptp(x[:5184])
                errors.append([abs(e).mean(), np.sqrt((e * e).mean())])
            mae, rmse = np.mean(errors, axis=0)
            result.append(
                {
                    "segment": name,
                    "origins": mask.sum(),
                    "model": model,
                    "n_mae": mae,
                    "n_rmse": rmse,
                }
            )
    write(root / "nasa_segments.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    segments(parser.parse_args().root)
