"""Summaries and paired two-way cluster bootstrap. All units are trajectory means."""

from pathlib import Path
import csv
import numpy as np
from simulator import SEEDS

TYPES = ["Step", "Cycle", "Pulse", "Switch"]
TESTS = ["fresh", "fresh48", "fresh9", "test", "legacy6", "burst", "unseen", "pulse"]
ACTORS = ["AC", "PPO", "DDQN", "RPPO"]
DYNAMIC = [
    "Score",
    "Global",
    "Down",
    *ACTORS,
    *["Aug" + x for x in ACTORS],
    "MPC",
    "SA-DW-DQN",
]
ABL = [
    "Prior",
    "NoScene",
    "EqualWeight",
    "OneStep",
    "NoDiff",
    "NoPrior",
    "NoForecast",
    "NoTrend",
    "Cold",
]
FIX = ["F" + str(i) for i in range(10, 201, 10)]
ALL = DYNAMIC + FIX + ABL


def metrics(lt):
    return np.concatenate((lt, ((lt[..., 1:2] / 200 - lt[..., 0:1]) / 2)), axis=-1)


def calc(name, m):
    return metrics(np.load(f"results/{name}/{m}.npz")["lt"])


def role(m):
    return "fixed" if m in FIX else "diagnostic" if m in ABL else "adaptive"


def write(n, cols, records):
    with open(n + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(records)


def run():
    rng = np.random.default_rng(765412)
    it = 5000
    wp = (
        np.concatenate(
            [rng.multinomial(24, np.full(24, 1 / 24), size=it) for _ in TYPES], axis=1
        )
        / 96
    )
    ws = rng.multinomial(10, np.full(10, 0.1), size=it) / 10
    totals = []
    seeds = []
    groups = []
    pairs = []
    bounds = []
    paths = []
    ops = []
    for key in TESTS:
        fold = Path("results") / key
        ref = calc(key, "SA-DW-DQN")
        ca = np.load(fold / "Cases.npz")
        s, n, b = ca["cases"]
        oracles = calc(key, "Oracle")
        bound = oracles.mean(0).diagonal()
        bounds.append([key, *bound])
        for m in ALL:
            arr = calc(key, m)
            means = arr.mean(1)
            avg = means.mean(0)
            sd = means.std(0, ddof=1) if len(means) > 1 else ["", "", ""]
            if m in DYNAMIC + ABL:
                assert (
                    (arr[..., 0] >= oracles[None, :, 0, 0] - 1e-8).all()
                    and (arr[..., 1] <= oracles[None, :, 1, 1] + 1e-8).all()
                    and (arr[..., 2] <= oracles[None, :, 2, 2] + 1e-8).all()
                )
                act = np.load(fold / (m + ".npz"))["act"].astype(int)
                switches = np.diff(
                    act,
                    axis=2,
                    prepend=np.broadcast_to(b[None, :, None], (len(act), len(b), 1)),
                )
                assert np.max(np.abs(switches)) <= 1
                ops.append(
                    [
                        key,
                        m,
                        np.mean(switches != 0),
                        np.mean(switches > 0),
                        np.mean(switches < 0),
                        np.mean(act + 1) * 10,
                    ]
                )
            totals.append(
                [
                    key,
                    m,
                    role(m),
                    len(means),
                    *avg,
                    *sd,
                    *list(ref.mean(1).mean(0) - avg),
                ]
            )
            for a, u in zip(means, SEEDS if len(means) > 1 else [0]):
                seeds.append([key, m, u, *a])
            for tag, idx in [("orderers", n * 2 + 3), ("initial", (b + 1) * 10)]:
                for val in np.unique(idx):
                    groups.append([key, m, tag, val, *arr[:, idx == val].mean((0, 1))])
            if key == "pulse":
                for p, v in zip([120, 140, 180, 200], np.array_split(arr, 4, axis=1)):
                    groups.append([key, m, "peak", p, *v.mean((0, 1))])
            if not key.startswith("fresh"):
                continue
            av = arr.reshape(len(arr), 96, -1, 3).mean(2)
            for i, v in enumerate(av.mean(0)):
                paths.append([key, m, TYPES[i // 24], i, *v])
            for p, v in zip(TYPES, np.array_split(av, 4, axis=1)):
                groups.append([key, m, "type", p, *v.mean((0, 1))])
            delta = ref.reshape(10, 96, -1, 3).mean(2) - av
            boot = np.stack(
                [np.sum(wp * (ws @ delta[:, :, k]), axis=1) for k in range(3)], axis=1
            )
            intervals = np.percentile(boot, [2.5, 97.5], axis=0)
            wins = (delta.mean(0)[:, 2] > 0).sum()
            pairs.append(
                [
                    key,
                    m,
                    int(wins),
                    *np.vstack([delta.mean((0, 1)), intervals]).T.ravel(),
                ]
            )
    write(
        "totals",
        "suite model role seed_count L TPS J sdL sdTPS sdJ diffL diffTPS diffJ",
        totals,
    )
    write("seed_results", "suite model seed L TPS J", seeds)
    write("groups", "suite model factor level L TPS J", groups)
    write(
        "paired",
        "suite comparator J_wins dL loL hiL dTPS loTPS hiTPS dJ loJ hiJ",
        pairs,
    )
    write("oracle", "suite minL maxTPS maxJ", bounds)
    write("path_results", "suite model class path L TPS J", paths)
    write("switching", "suite model change increase decrease mean_block", ops)


if __name__ == "__main__":
    run()
