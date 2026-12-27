from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch as t

from agents import LEARN, Agent, prep, rollout
from design import DATA, SEEDS, bench, out, path, sa, setmodel, suite, surface, write
from matched import ALL, OFF, forest, loadrf

CORE = ["LearningChain", "AdaChain", *LEARN, "IQL", "XQL", "MPC", sa.chosen]
EXTRA = [
    *ALL,
    "EqualWeight",
    "NoForecast",
    "NoScene",
    "NoDiff",
    "Plan",
    "Interp",
    "EqualMix",
    "eta02",
    "eta08",
    "eta12",
    "Down",
]
FIX = ["LearningChain", "MPC", "Plan", "Down"]


@lru_cache(None)
def load(m, seed):
    if m == "AdaChain":
        return loadrf(seed)
    if m in LEARN + OFF:
        net = Agent(m if m in LEARN else "RLChain")
    else:
        net = sa.Residual()
    folder = out
    if m in ("EqualMix", "Interp"):
        m = sa.chosen
    if m.startswith("eta"):
        folder = out / m
        m = sa.chosen
    net.load_state_dict(
        t.load(folder / "fit" / f"{m}_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


@t.no_grad()
def act(s, m, seed, X):
    if m == "AdaChain":
        return forest(load(m, seed), s, X)
    if m in LEARN + OFF:
        return rollout(load(m, seed), s, X)
    if m == "Down":
        return np.maximum(s[1][2][:, None] - np.arange(1, s[2] + 1), 0)
    if m == "MPC":
        c = sa.prepare(s, tuple(sa.config["mpc"]))
        q = c[1]
    else:
        if m in ("EqualMix", "Interp"):
            setmodel("equal" if m == "EqualMix" else "slice")
        cfg = sa.TRIALS[sa.chosen]
        if m.startswith("eta"):
            a = list(cfg[0])
            a[2] = float(m[3:]) / 100
            sa.TRIALS[sa.chosen] = (tuple(a), *cfg[1:])
        c = sa.prepare_policy(s, m if m in sa.ABL else sa.chosen)
        sa.TRIALS[sa.chosen] = cfg
        if m in ("EqualMix", "Interp"):
            setmodel()
        q = c[1]
        if m == "LearningChain":
            y = c[0].numpy()[:, 15:].reshape(-1, 20, 2)
            z = (y - y.min(1, keepdims=True)) / np.maximum(
                np.ptp(y, 1, keepdims=True), 1e-7
            )
            goal = (z[:, :, 1] - z[:, :, 0]).argmax(1).reshape(-1, s[2])[c[2]]
            b = s[1][2]
            ans = []
            for g in goal.T:
                b = b + np.sign(g - b)
                ans.append(b)
            return np.stack(ans, 1)
        if m != "Plan":
            y = load(m, seed)(c[0]).numpy()
            q = y if m == "AllZero" else q + 0.25 * y
    return np.rint(sa.roll(s, c, q)[:, :, 1] / 10 - 1).astype(int)


def metrics(s, b):
    e, (i, n, b0), H = s
    shift = np.diff(np.c_[b0, b], axis=1)
    assert b.min() >= 0 and b.max() < 20 and abs(shift).max() <= 1
    l, p = (
        e.y[i[:, None] + np.arange(H), n[:, None], b].astype(float).transpose(2, 0, 1)
    )
    L, T = l.mean(1), p.mean(1)
    return np.c_[
        L,
        T,
        0.5 * (T / 200 - L),
        (b == 0).mean(1),
        (shift != 0).mean(1),
        np.percentile(l, 95, axis=1),
        np.mean(l > 1, axis=1),
    ]


fields = "L,TPS,J,min_share,switch,p95,over1"


def main():
    held = surface(True)
    results = []
    details = []
    byday = []
    pair = []
    for ds in DATA + ["NewPaths", "Order9"]:
        s = suite(
            path(ds)[None, -1752:] if ds in DATA else bench.workloads(809173, 12, 288),
            held,
            ds == "Order9",
        )
        setmodel()
        X = prep(s)
        # prediction and decision code cannot observe the scoring surface
        blind = (
            SimpleNamespace(rate=s[0].rate, pred=s[0].pred, y=np.zeros_like(s[0].y)),
            s[1],
            s[2],
        )
        values = {}
        archive = {}
        for m in CORE + EXTRA:
            stats = []
            tr = []
            for seed in [17] if m in FIX else SEEDS:
                b = act(blind, m, seed, X)
                tr.append(b.astype("uint8"))
                u = metrics(s, b)
                stats.append(u)
                details.append([ds, m, seed, *u.mean(0)])
                if ds in DATA:
                    for k in range(6):
                        idx = s[1].copy()
                        idx[0] += k * 288
                        if k:
                            idx[2] = b[:, k * 288 - 1]
                        byday.append(
                            [
                                ds,
                                m,
                                seed,
                                k + 1,
                                *metrics(
                                    (s[0], idx, 288), b[:, k * 288 : (k + 1) * 288]
                                ).mean(0),
                            ]
                        )
            archive[m] = np.stack(tr)
            stats = np.array(stats)
            values[m] = (
                stats[:, :, 2].reshape(len(tr), -1, 4 if ds == "Order9" else 12).mean(2)
            )
            results.append(
                [
                    ds,
                    m,
                    *stats.mean((0, 1)),
                    np.std(stats[:, :, 2].mean(1), ddof=1) if len(tr) > 1 else "",
                ]
            )
            print(ds, m, np.round(stats.mean((0, 1))[:5], 6), flush=True)
        if ds not in DATA:
            g = np.random.default_rng(9876)
            ix = (
                g.integers(0, 12, (5000, 4, 12)) + np.arange(4)[None, :, None] * 12
            ).reshape(5000, 48)
            seeds = g.integers(0, 3, (5000, 3))
            for m, z in values.items():
                d = values[sa.chosen] - z
                reps = d[seeds[:, :, None], ix[:, None, :]].mean((1, 2))
                pair.append(
                    [
                        ds,
                        m,
                        d.mean(),
                        *np.percentile(reps, [2.5, 97.5]),
                        (d.mean(0) > 0).sum(),
                    ]
                )
        np.savez_compressed(out / f"{ds}.npz", **archive)
    write("summary.csv", "dataset,method," + fields + ",sdJ", results)
    write("seed.csv", "dataset,method,seed," + fields, details)
    write("days.csv", "dataset,method,seed,day," + fields, byday)
    write("paired.csv", "dataset,method,dJ,low,high,wins", pair)


if __name__ == "__main__":
    main()
