"""Evaluate only the locked CFAD fits. No optimizer or baseline model is run."""

import argparse
import csv
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from train import BASE, DATA, SEEDS, forecast, metrics, prepare


@torch.inference_mode()
def evaluate(root):
    selection = json.loads((root / "selection.json").read_text())
    folder = root / "validation"
    target = root / "test"
    target.mkdir(exist_ok=True)
    records = []
    for ds in DATA:
        config = selection[ds]["config"]
        for seed in SEEDS:
            tag = f"{ds}_{config}_{seed}"
            weights = folder / f"{tag}.pt"
            if (
                sha256(weights.read_bytes()).hexdigest()
                != selection[ds]["weights"][str(seed)]
            ):
                raise ValueError("Locked weights changed")
            meta = json.loads((folder / f"{tag}.json").read_text())
            m, seq, x, n, mu, sd, _ = prepare(ds, config, seed, final=True)
            np.testing.assert_allclose([mu, sd], [meta["mu"], meta["sd"]], rtol=1e-12)
            m.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
            histories = seq[n - 48 :, :48]
            truth = np.lib.stride_tricks.sliding_window_view(x[n:], 6)
            pred = forecast(m, histories, mu, sd)
            assert pred.shape == truth.shape == (1723, 6) and np.isfinite(pred).all()
            np.savez_compressed(
                target / f"{ds}_{seed}.npz", arr=np.stack([truth, pred])
            )
            delta = pred - truth
            times = []
            for _ in range(45):
                t = time.perf_counter_ns()
                m(histories[:1])
                times.append((time.perf_counter_ns() - t) / 1e6)
            row = dict(
                dataset=ds,
                model="CFAD",
                config=config,
                seed=seed,
                params=meta["params"],
                seconds=meta["sec"],
                forward_ms=float(np.median(times[5:])),
                **metrics(delta),
            )
            for h in (1, 6):
                for key, v in metrics(delta[:, h - 1]).items():
                    row[f"h{h}_{key}"] = v
            records.append(row)
            print(ds, seed, row["mae"], row["rmse"])
    with (root / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    evaluate(parser.parse_args().root)
