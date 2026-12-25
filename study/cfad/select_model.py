"""Freeze one setting per series using validation data exclusively."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from train import BASE, CONFIGS, DATA, SEEDS


def save_inference(root, selected):
    from train import prepare

    info = {}
    for ds, entry in selected.items():
        m, *_ = prepare(ds, entry["config"], 17)
        info[ds] = {
            "config": entry["config"],
            "model": {
                "space": m.space,
                "local": m.local,
                "period": m.period,
                "direct": m.direct,
            },
        }
    (root / "inference.json").write_text(json.dumps(info, indent=2) + "\n")


def select(root):
    folder = root / "validation"
    rows = []
    selected = {}
    for dataset in DATA:
        current = []
        for config in CONFIGS:
            runs = []
            for seed in SEEDS:
                tag = f"{dataset}_{config}_{seed}"
                r = json.loads((folder / f"{tag}.json").read_text())
                assert (r["dataset"], r["config"], r["seed"]) == (dataset, config, seed)
                assert r["rmse"] == min(x["rmse"] for x in r["valid"])
                runs.append(r)
            current.append(
                {
                    "dataset": dataset,
                    "config": config,
                    "mae": mean(r["mae"] for r in runs),
                    "rmse": mean(r["rmse"] for r in runs),
                }
            )
        # Minimize worst percentage regret between validation MAE and RMSE.
        for item in current:
            item["regret"] = max(
                item[k] / min(w[k] for w in current) - 1 for k in ("mae", "rmse")
            )
        best = min(current, key=lambda x: (x["regret"], x["rmse"], x["config"]))
        choice = best["config"]
        selected[dataset] = {
            "config": choice,
            "weights": {
                str(s): sha256(
                    (folder / f"{dataset}_{choice}_{s}.pt").read_bytes()
                ).hexdigest()
                for s in SEEDS
            },
        }
        rows.extend(current)
        print(dataset, choice, best["regret"])
    with (root / "validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save_inference(root, selected)
    with (root / "selection.json").open("x") as f:
        f.write(json.dumps(selected, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    select(parser.parse_args().root)
