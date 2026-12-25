"""Audit stored predictions and compute equally weighted dataset means."""

import csv
import json

import numpy as np

from protocol import DATA, NAMES, OUTPUT, SEEDS, TARGETS, data
from valid import score


def write(name, rows):
    with (OUTPUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run():
    ext = DATA == ["BPD3", "BPD4"]
    models = NAMES + ["Cooperative", "Equal"] + (["Calibrated"] if ext else [])
    keys = ["mae", "rmse", "mape"]
    splits = []
    trials = []
    summary = []
    detail = []
    configs = []
    tails = []
    for ds in DATA:
        x, y, rows, tr, va, te = data(ds)
        assert (y > 0).all()
        for part, idx in [("train", tr), ("valid", va), ("test", te)]:
            splits.extend(
                {"dataset": ds, "partition": part, "source_row": int(rows[i]) + 2}
                for i in idx
            )
        for model in models:
            for j, key in enumerate(TARGETS):
                scale = np.ptp(y[tr, j])
                all_scores = []
                errors = []
                for seed in SEEDS:
                    path = OUTPUT / ds / model / f"{key}_{seed}.npz"
                    with np.load(path, allow_pickle=False) as z:
                        p = z["test"]
                        v = z["valid"]
                        meta = json.loads(str(z["meta"]))
                    assert (
                        p.shape == (len(te),)
                        and v.shape == (len(va),)
                        and np.isfinite(p).all()
                    )
                    s = score(y[te, j], p)
                    errors.append((p - y[te, j]) ** 2)
                    trials.append(
                        {
                            "dataset": ds,
                            "model": model,
                            "target": key,
                            "seed": seed,
                            "scale": scale,
                            "mae": s[0],
                            "rmse": s[1],
                            "mape": s[2],
                            "seconds": meta.get("seconds", ""),
                        }
                    )
                    all_scores.append(s / [scale, scale, 1])
                    if model == "Cooperative":
                        configs.append(
                            {
                                "dataset": ds,
                                "target": key,
                                "seed": seed,
                                "chosen": meta["config"],
                                "candidates": len(meta["valid_scores"]),
                            }
                        )
                if model == "Cooperative" and j == 0:
                    mse = np.mean(errors, 0)
                    for k in np.argsort(-mse)[:3]:
                        tails.append(
                            {
                                "dataset": ds,
                                "source_row": int(rows[te[k]]) + 2,
                                "rate": x[te[k], 0],
                                "capacity": x[te[k], 1],
                                "latency": y[te[k], j],
                                "squared_error_share": mse[k] / mse.sum(),
                            }
                        )
                row = {"dataset": ds, "model": model, "target": key}
                for k, a in zip(keys, np.array(all_scores).T):
                    row[k] = float(a.mean())
                    row[k + "_sd"] = float(a.std(ddof=1))
                detail.append(row)
    for model in models:
        row = {"model": model}
        for target in TARGETS:
            for k in keys:
                vals = [
                    a[k]
                    for a in detail
                    if a["model"] == model and a["target"] == target
                ]
                assert len(vals) == len(DATA)
                row[target + "_" + k] = float(np.mean(vals))
        summary.append(row)
    write("splits.csv", splits)
    write("largest_errors.csv", tails)
    write("per_seed.csv", trials)
    write("by_dataset.csv", detail)
    write("configuration.csv", configs)
    if ext:
        write("external.csv", summary)
    else:
        write("table_3_4.csv", summary[:-1])
    write("fusion_ablation.csv", summary[len(NAMES) :])
    for r in summary:
        print(r["model"], np.round(list(r.values())[1:], 6))
    for key in list(summary[0])[1:]:
        best = min(summary[: len(NAMES)], key=lambda r: r[key])
        print(
            key,
            best["model"],
            round(100 * (1 - summary[len(NAMES)][key] / best[key]), 2),
        )
    for r in detail:
        if r["model"] == "Cooperative":
            comps = [
                q
                for q in detail
                if q["dataset"] == r["dataset"]
                and q["target"] == r["target"]
                and q["model"] in NAMES
            ]
            print(
                r["dataset"],
                r["target"],
                [1 + sum(q[k] < r[k] for q in comps) for k in keys],
            )


if __name__ == "__main__":
    run()
