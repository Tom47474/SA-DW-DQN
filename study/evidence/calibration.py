"""Latency calibration on training and validation groups only, using the frozen pool."""

import json
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "regression"))
from protocol import DATA
from cooperative import KFold, SEEDS, experts, gating, relative_scores, data


def evaluate(ds):
    x, y, _, tr, va, _ = data(ds)
    X, Y, Q = x[tr], y[tr, 0], x[va]
    labels = y[va, 0]
    kernel = softmax(-2 * cdist(gating(Q), gating(X)), axis=1)
    store = {}
    for seed in SEEDS:
        old = ROOT.parent / "regression" / "results" / ds / "Cooperative"
        with np.load(old / f"latency_{seed}.npz") as archive:
            base = archive["valid"]
            size = int(
                json.loads(str(archive["meta"]))["config"]
                .removeprefix("blend_")
                .split("_")[0]
            )
        p = experts(X, Y, Q, seed, 0)[0][:, :size]
        cv = np.empty((len(X), size))
        for a, b in KFold(4, shuffle=True, random_state=seed).split(X):
            cv[b] = experts(X[a], Y[a], X[b], seed, 0)[0][:, :size]
        err = np.abs(cv - Y[:, None])
        mae = kernel @ err
        rmse = np.sqrt(kernel @ err**2)
        spread = p.std(1)
        g = np.minimum(0.45, spread / (spread + np.median(cv.std(1)) + 1e-8))
        pred = {"original": base}
        for beta in [0, 0.5, 1]:
            weights = softmax(
                -2 * np.log((1 - beta) * mae + beta * rmse + 1e-7), axis=1
            )
            local = (p * weights).sum(1)
            for tag, share in [("none", 0), ("adaptive", g)]:
                pred[f"local_{beta}_{tag}"] = (1 - share) * local + share * np.median(
                    p, 1
                )
        store[ds + str(seed)] = np.column_stack(list(pred.values()))
    np.savez_compressed(ROOT / f"valid_{ds}.npz", **store, index=va, methods=list(pred))
    scores = np.mean([relative_scores(labels, a) for a in store.values()], axis=0)
    for k, s in zip(pred, scores):
        yield [ds, k, *s, int(all(s <= scores[0]))]


if __name__ == "__main__":
    with (ROOT / "latency_validation.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task", "mode", "MAE", "RMSE", "MAPE", "noninferior_all"])
        for ds in DATA:
            writer.writerows(evaluate(ds))
            print(ds, flush=True)
