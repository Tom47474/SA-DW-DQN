"""Recompute legacy diagnostics, robustness, weighting trade-offs and latency."""

import time
from types import SimpleNamespace

import numpy as np
import torch as t

from agents import LEARN, features
from design import (
    DATA,
    SEEDS,
    S,
    bench,
    forecast,
    out,
    path,
    sa,
    setmodel,
    suite,
    surface,
    write,
)
from evaluate_control import FIX, act, fields, load, metrics
from matched import OFF


def history():
    rows = []
    for ds in ["legacy6", "fresh"]:
        d = S / "replay/results" / ds
        down = np.load(d / "Down.npz")["act"]
        for m in [
            "AC",
            "PPO",
            "RPPO",
            "DDQN",
            "AugPPO",
            "AugAC",
            "AugRPPO",
            "AugDDQN",
            "MPC",
            sa.chosen,
            "Down",
        ]:
            a = np.load(d / (m + ".npz"))["act"]
            rows.append(
                [
                    ds,
                    m,
                    (a == 0).mean(),
                    (a == down).mean(),
                    (a == down).all((1, 2)).sum(),
                    len(a),
                ]
            )
    write("legacy.csv", "set,method,min_share,agreement,exact_seeds,seeds", rows)


def perturb():
    rows = []
    tab = surface(True)
    for ds in DATA:
        raw = path(ds)[None, -1752:]
        s = suite(raw, tab)
        clean = np.load(out / (ds + ".npz"))
        g = np.random.default_rng(2026)
        noise = g.normal(size=raw.shape)
        for typ, levels in [
            ("noise", [0, 0.05, 0.1, 0.2, 0.3]),
            ("bias", [-0.2, -0.1, 0.1, 0.2]),
            ("lag", [1, 2, 3]),
        ]:
            for v in levels:
                obs = (
                    np.pad(raw, ((0, 0), (v, 0)), mode="edge")[:, : raw.shape[1]]
                    if typ == "lag"
                    else raw * (1 + v * (noise if typ == "noise" else 1))
                )
                u = suite(obs.clip(10, 200).astype("f"), np.zeros_like(tab))
                for m in [sa.chosen, "MPC", "LearningChain"]:
                    for j, seed in enumerate([17] if m in FIX else SEEDS):
                        b = act(u, m, seed, None)
                        if not v:
                            assert np.array_equal(b, clean[m][j])
                        rows.append(
                            [
                                ds,
                                typ,
                                v,
                                m,
                                seed,
                                (b != clean[m][j]).mean(),
                                *metrics(s, b).mean(0),
                            ]
                        )
    write("perturb.csv", "dataset,kind,level,method,seed,changed," + fields, rows)


def trade():
    rows = []
    for ds in DATA + ["NewPaths", "Order9"]:
        s = suite(
            path(ds)[None, -1752:] if ds in DATA else bench.workloads(809173, 12, 288),
            surface(True),
            ds == "Order9",
        )
        e, (i, n, b), H = s
        records = np.load(out / (ds + ".npz"))
        for m in ["EqualWeight", "eta02", sa.chosen, "eta08", "eta12", "MPC", "Plan"]:
            for seed, a in zip(SEEDS, records[m]):
                k = i[:, None] + np.arange(H)
                l, p = e.y[k, n[:, None], a].astype(float).transpose(2, 0, 1)
                for zone, flag in [
                    ("low", e.rate[k - 1] < 80),
                    ("mid", (e.rate[k - 1] >= 80) & (e.rate[k - 1] < 130)),
                    ("high", e.rate[k - 1] >= 130),
                ]:
                    if flag.any():
                        rows.append(
                            [
                                ds,
                                m,
                                seed,
                                zone,
                                flag.sum(),
                                l[flag].mean(),
                                p[flag].mean(),
                                0.5 * (p[flag] / 200 - l[flag]).mean(),
                            ]
                        )
    write("load.csv", "dataset,method,seed,zone,count,L,TPS,J", rows)


@t.no_grad()
def timing():
    import platform

    rows = []
    for ds in DATA:
        raw = path(ds)[-1752:]
        for m in [sa.chosen, "MPC", "LearningChain", "AllMINTO", "XQL", "PQN"]:
            net = None if m in FIX else load(m, 17)

            def run(v):
                p = forecast.predict(v[None])[0].clip(10, 200)
                e = SimpleNamespace(pred=p, rate=v)
                args = e, np.array([23]), np.array([1])
                if m == "MPC":
                    q = sa.features(*args, tuple(sa.config["mpc"]))[1]
                else:
                    x, q = sa.policy_state(*args, sa.chosen)
                    if m == "LearningChain":
                        y = x[:, 15:].reshape(20, 2)
                        a = (y - y.min(0)) / np.maximum(np.ptp(y, 0), 1e-7)
                        return np.sign((a[:, 1] - a[:, 0]).argmax() - 9)
                    if m in LEARN + OFF:
                        return (
                            net(t.from_numpy(features(x, np.array([9]))))
                            .argmax()
                            .item()
                            - 1
                        )
                    q = q + 0.25 * net(t.from_numpy(x)).numpy()
                return q[0, 8:11].argmax() - 1

            for i in range(325):
                start = time.perf_counter_ns()
                a = run(raw[i : i + 24])
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= 25:
                    rows.append([ds, m, i - 25, a, elapsed])
    write("timing.csv", "dataset,method,index,move,ms", rows)
    (out / "platform.txt").write_text(
        f"{platform.system()} {platform.machine()} / Python {platform.python_version()} / torch {t.__version__} / numpy {np.__version__}\n"
    )


if __name__ == "__main__":
    setmodel()
    history()
    trade()
    timing()
    perturb()
