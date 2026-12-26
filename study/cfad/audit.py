"""Rebuild Table 3-2 using only the saved test outputs, without model inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
STUDY = BASE.parent
SERIES = ["Reserve", "BTCUSDT", "Mempool"]
MEASURES = ("mae", "rmse", "h1_mae", "h1_rmse", "h6_mae", "h6_rmse")


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(root):
    with (root / "per_seed.csv").open() as f:
        runs = {(r["dataset"], int(r["seed"])): r for r in csv.DictReader(f)}
    assert len(runs) == 9
    selection = json.loads((root / "selection.json").read_text())
    models = [x["name"] for x in json.loads((STUDY / "rows.json").read_text())[:9]] + [
        "CFAD"
    ]
    summary = []
    for ds in SERIES:
        v = np.loadtxt(
            STUDY / "inputs" / f"{ds}_5min.csv", delimiter=",", skiprows=1, usecols=4
        )
        scale = np.ptp(v[:5184])
        truth = np.lib.stride_tricks.sliding_window_view(v[-1728:], 6)
        for model in models:
            data = []
            for seed in (17, 29, 43):
                if model == "CFAD":
                    path = root / "test" / f"{ds}_{seed}.npz"
                    record = runs[ds, seed]
                    assert record["config"] == selection[ds]["config"]
                    ref = [float(record[k]) for k in MEASURES]
                else:
                    tag = f"ts_{model}_{ds}_{seed}"
                    path = STUDY / "outputs" / f"{tag}.npz"
                    record = json.loads(
                        (STUDY / "metrics" / (tag + ".json")).read_text()
                    )
                    ref = [
                        record[k] if "_" not in k else record[k[:2]][k[3:]]
                        for k in MEASURES
                    ]
                with np.load(path, allow_pickle=False) as z:
                    a = z["arr"]
                assert a.shape == (2, 1723, 6) and np.isfinite(a).all()
                np.testing.assert_array_equal(a[0], truth)
                error = a[1] - truth
                values = []
                for e in [error, error[:, 0], error[:, -1]]:
                    values.extend([np.mean(np.abs(e)), np.sqrt(np.mean(e**2))])
                np.testing.assert_allclose(values, ref, rtol=1e-10, atol=1e-12)
                data.append(values)
            out = {"dataset": ds, "model": model, "seeds": 3, "training_range": scale}
            for name, values in zip(MEASURES, np.array(data).T):
                out[name] = np.mean(values)
                out[name + "_sd"] = np.std(values, ddof=1)
                out["n_" + name] = np.mean(values) / scale
            summary.append(out)
    write(root / "summary.csv", summary)
    table = []
    for model in models:
        row = {"model": model}
        for ds in SERIES:
            col = next(r for r in summary if r["dataset"] == ds and r["model"] == model)
            for k in ("mae", "rmse"):
                row[f"{ds}_{k}"] = format(col["n_" + k], ".4f")
        table.append(row)
    write(root / "table_3_2.csv", table)
    gaps = []
    for ds in SERIES:
        subset = [r for r in summary if r["dataset"] == ds]
        for k in ("mae", "rmse"):
            baseline = min(subset[:-1], key=lambda r: r[k])
            own = subset[-1]
            gain = (1 - own[k] / baseline[k]) * 100
            gaps.append(
                {
                    "dataset": ds,
                    "metric": k,
                    "cfad": own[k],
                    "cfad_sd": own[k + "_sd"],
                    "best_external": baseline["model"],
                    "baseline": baseline[k],
                    "baseline_sd": baseline[k + "_sd"],
                    "reduction_pct": gain,
                }
            )
            print(ds, k, own[k], baseline["model"], baseline[k], round(gain, 3))
    write(root / "comparison.csv", gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    audit(parser.parse_args().root)
