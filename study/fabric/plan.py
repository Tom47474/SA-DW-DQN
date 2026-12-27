"""Specify a peak-hour workload from existing archived decisions. No network access."""

import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "control"))
from design import DATA, S, lookup, path, surface

out = HERE.parent / "control" / "refine" / "results"

METHODS = ["Fixed50", "LearningChain", "MPC", "SA-DW-DQN"]


def save(name, fields, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split(","))
        w.writerows(rows)


def build():
    plans = []
    estimates = []
    score_table = surface(True)
    for ds in DATA:
        # The time subset depends solely on the offered load, never a method's score.
        rates = path(ds)[-1728:]
        first = int(rates.reshape(-1, 12).mean(axis=1).argmax()) * 12
        hours = rates[first : first + 12]
        stamps = list(csv.reader(open(S / "inputs" / f"{ds}_5min.csv")))[-1728:]
        actions = np.load(out / f"{ds}.npz")
        # First seed, 3 orderers, initial capacity 50 at the start of the full replay.
        for m in METHODS:
            b = np.full(1728, 4) if m == "Fixed50" else actions[m][0, 0].astype(int)
            previous = 4 if first == 0 else int(b[first - 1])
            selected = b[first : first + 12]
            assert np.max(abs(np.diff(np.r_[previous, selected]))) <= 1
            for k, (rate, a) in enumerate(zip(hours, selected)):
                plans.append(
                    [
                        ds,
                        m,
                        k + 1,
                        first + k + 1,
                        stamps[first + k][0],
                        round(float(rate), 6),
                        10 * (previous + 1),
                        10 * (a + 1),
                    ]
                )
                previous = a
            l, p = lookup(score_table, hours)[np.arange(12), 0, selected].mean(
                0, dtype=float
            )
            estimates.append(["PROJECTION_ONLY", ds, m, l, p, 0.5 * (p / 200 - l)])
    save(
        "schedule.csv",
        "dataset,method,window,test_window,source_time,rate_tps,previous_size,size",
        plans,
    )
    save("projections.csv", "evidence,dataset,method,latency_s,tps,J", estimates)


if __name__ == "__main__":
    build()
