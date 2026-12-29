"""Replay the frozen policy, score each action and retain the external comparator records."""

import csv
import json
from types import SimpleNamespace

import numpy as np

from policy import ETA, METHOD, RESULT, VARIANTS, actions

# isort: split
# Load the replay bootstrap above before importing the parent module.
from design import DATA, SEEDS, bench, out, path, setmodel, suite, surface
from evaluate_control import CORE, act, fields, metrics

CFG = json.loads((RESULT / "config.json").read_text())
choice = json.loads((RESULT / "fit_choice.json").read_text())
CFG["aligned"] = choice["aligned"][-1] > choice["archived"][-1]
SUITES = DATA + ["NewPaths", "Order9", "Confirm", "Confirm9"]
FRESH = 20261229
CONTROL = (
    [
        "Original",
        "Down",
        "NoGuard",
        "NoProjection",
        "CoopPlan",
        "NoTransfer",
        "EqualMix",
        "Interp",
        "Plan",
    ]
    + VARIANTS
    + [v for v in ETA.values() if v != METHOD]
)


def save(name, header, rows):
    with open(RESULT / (name + ".csv"), "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split(","))
        w.writerows(rows)


def data(ds, tab):
    s = suite(
        path(ds)[None, -1752:]
        if ds in DATA
        else bench.workloads(FRESH if ds.startswith("Confirm") else 809173, 12, 288),
        tab,
        ds.endswith("9"),
    )
    # Evaluation has no carry-over queue. Below the first held-out
    # measurement, endpoint interpolation can exceed the offered load.
    # Limit completions after interpolation, without changing policy inputs.
    e = s[0]
    np.minimum(e.y[..., 1], e.rate[:, None, None], out=e.y[..., 1])
    return s


def blind(s):
    e, idx, H = s
    return SimpleNamespace(rate=e.rate, pred=e.pred), idx, H


def run(s, m, **changes):
    cfg = {**CFG, **changes}
    if m in ETA.values():
        cfg.update(eta=next(k for k, v in ETA.items() if v == m))
    elif m == "NoGuard":
        cfg.update(threshold=0)
    elif m == "NoProjection":
        cfg.update(depth=1)
    elif m == "CoopPlan":
        cfg.update(mix=0.0)
    elif m == "Plan":
        cfg.update(alpha=0, seeds=(17,))
    elif m == "AllZero":
        cfg.update(alpha=1.0, variant=m)
    else:
        cfg.update(variant=m)
    return actions(s, **cfg)


def replay(ds, s):
    fresh = ds.startswith("Confirm")
    archive = {}
    if not fresh:
        with np.load(out / f"{ds}.npz") as z:
            for m in CORE[:-1] + ["Down", METHOD]:
                archive["Original" if m == METHOD else m] = z[m]
    else:
        setmodel()
        for m in ["LearningChain", "MPC", "Down", METHOD]:
            # Legacy helper roll expects a y array. Only zeros are visible.
            e, (_i, _n, _b), H = s
            empty = SimpleNamespace(
                rate=e.rate, pred=e.pred, y=np.zeros((len(e.rate), 4, 20, 2), "f")
            )
            archive["Original" if m == METHOD else m] = np.array(
                [
                    act((empty, s[1], H), m, seed, None)
                    for seed in (SEEDS if m == METHOD else [17])
                ],
                dtype=np.uint8,
            )
    for m in [METHOD] + CONTROL[2:]:
        if m == "NoTransfer" and not ds.endswith("9"):
            continue
        archive[m] = run(s, m)
    np.savez_compressed(RESULT / f"{ds}.npz", **archive)
    return archive


def paired(ds, values):
    g = np.random.default_rng(9876)
    ix = (g.integers(0, 12, (5000, 4, 12)) + np.arange(4)[None, :, None] * 12).reshape(
        5000, 48
    )
    seeds = g.integers(0, 3, (5000, 3))
    for m, v in values.items():
        delta = values[METHOD] - v
        bs = delta[seeds[:, :, None], ix[:, None, :]].mean((1, 2))
        yield [
            ds,
            m,
            delta.mean(),
            *np.percentile(bs, [2.5, 97.5]),
            (delta.mean(0) > 0).sum(),
        ]


def report(*, rescore=False):
    summary = []
    seedrows = []
    pairs = []
    curves = []
    days = []
    load = []
    tab = surface(True)
    for ds in SUITES:
        s = data(ds, tab)
        if rescore:
            with np.load(RESULT / f"{ds}.npz", allow_pickle=False) as z:
                archive = {m: z[m] for m in z.files}
        else:
            archive = replay(ds, blind(s))
        vals = {}
        for m, tr in archive.items():
            stats = np.array([metrics(s, b.astype(int)) for b in tr])
            av = stats.mean((0, 1))
            summary.append(
                [
                    ds,
                    m,
                    *av,
                    np.std(stats[:, :, 2].mean(1), ddof=1) if len(tr) > 1 else "",
                ]
            )
            if m in [METHOD, "Original", "MPC", "Down", "NoTransfer"]:
                print(ds, m, np.round(av, 7), flush=True)
            for b, seed, y in zip(tr, SEEDS, stats):
                seedrows.append([ds, m, seed, *y.mean(0)])
                if ds in DATA:
                    for j in range(6):
                        i = s[1].copy()
                        i[0] += j * 288
                        if j:
                            i[2] = b[:, j * 288 - 1]
                        days.append(
                            [
                                ds,
                                m,
                                seed,
                                j + 1,
                                *metrics(
                                    (s[0], i, 288),
                                    b[:, j * 288 : (j + 1) * 288].astype(int),
                                ).mean(0),
                            ]
                        )
                if m in ETA.values():
                    e, (start, n, _), H = s
                    k = start[:, None] + np.arange(H)
                    mask = e.rate[k - 1] >= 130
                    if mask.any():
                        l, p = e.y[k, n[:, None], b][mask].astype(float).mean(0)
                        load.append([ds, m, seed, int(mask.sum()), l, p])
            if ds not in DATA:
                vals[m] = stats[:, :, 2].reshape(len(tr), 48, -1).mean(-1)
                for seed, v in zip(SEEDS, vals[m]):
                    curves.extend([ds, m, seed, k, j] for k, j in enumerate(v))
        if vals:
            pairs.extend(paired(ds, vals))
    save("summary", "dataset,method," + fields + ",sdJ", summary)
    save("seed", "dataset,method,seed," + fields, seedrows)
    save("days", "dataset,method,seed,day," + fields, days)
    save("paired", "dataset,method,dJ,low,high,wins", pairs)
    save("paths", "dataset,method,seed,trajectory,J", curves)
    save("high", "dataset,method,seed,count,L,TPS", load)
    for letter, ds, cols in [("a", SUITES[:5], ["J"]), ("b", DATA, ["L", "TPS"])]:
        save(
            "table_4_5_" + letter,
            "method," + ",".join(d + "_" + k for d in ds for k in cols),
            [
                [m]
                + [
                    next(
                        row[2 + fields.split(",").index(k)]
                        for row in summary
                        if row[:2] == [d, m]
                    )
                    for d in ds
                    for k in cols
                ]
                for m in CORE
            ],
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rescore", action="store_true",
        help="Compute metrics from saved actions without rerunning policies.",
    )
    report(rescore=parser.parse_args().rescore)
