"""Check all archived actions and reported metrics without network or training."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch as t

from design import DATA, B, S, bench, out, path, surface


def read(f):
    with (out / f).open() as src:
        return list(csv.DictReader(src))


def check():
    p = read("partition.csv")
    assert len({i["zero_based_index"] for i in p}) == len(p) == 3120
    assert [sum(x["role"] == i for x in p) for i in ("train", "hold", "novel")] == [
        1200,
        1140,
        780,
    ]
    tab = surface(True)
    rows = read("summary.csv")
    assert len(rows) == 135
    for ds in DATA + ["NewPaths", "Order9"]:
        raw = path(ds)[None, -1752:] if ds in DATA else bench.workloads(809173, 12, 288)
        mat = np.load(out / f"{ds}.npz")
        # reconstruct next-window TPS and latency directly from recorded actions
        v = raw[:, 24:].astype(float)
        n = np.array([3] if ds == "Order9" else [0, 1, 2])
        loads = np.repeat(v, len(n) * 4, axis=0)
        node = np.tile(np.repeat(n, 4), len(v))[:, None]
        init = np.tile([4, 9, 14, 19], len(v) * len(n))
        assert len(mat.files) == 27
        for r in rows:
            if r["dataset"] != ds:
                continue
            a = mat[r["method"]].astype(int)
            assert a.shape[1:] == loads.shape and a.min() >= 0 and a.max() <= 19
            assert (
                abs(a[:, :, 0] - init).max() <= 1
                and abs(np.diff(a, axis=-1)).max() <= 1
            )
            u = loads.astype(int)
            lo = tab[u, node, a].astype(float)
            hi = tab[np.minimum(u + 1, 200), node, a]
            y = lo + (loads - u)[None, :, :, None] * (hi - lo)
            l, tps = y.mean((0, 1, 2))
            np.testing.assert_allclose(
                [l, tps, 0.5 * (tps / 200 - l), np.mean(a == 0)],
                [float(r[k]) for k in ["L", "TPS", "J", "min_share"]],
                atol=1.0e-6,
                rtol=1.0e-7,
            )
        print(ds, len(mat.files), "verified")
    assert (
        len(read("chapter3/six.csv")) == 27 and len(read("chapter3/fusion.csv")) == 12
    )
    for ds in DATA:
        v = np.loadtxt(
            S / "inputs" / f"{ds}_5min.csv", delimiter=",", skiprows=1, usecols=4
        )
        y = np.lib.stride_tricks.sliding_window_view(v[-1728:], 6)
        for r in read("chapter3/six.csv"):
            if r["data"] != ds:
                continue
            pred = np.load(out / "chapter3" / f"{ds}_{r['setting']}_{r['seed']}.npz")[
                "pred"
            ]
            err = (pred - y) / np.ptp(v[:5184])
            np.testing.assert_allclose(
                [abs(err).mean(), np.mean(err**2) ** 0.5],
                [float(r["mae"]), float(r["rmse"])],
            )
    print("six-step forecasts verified")


def legacy():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for k in ["env.npz", "perf.npy", "models", "augmodels", "config.json"]:
            Path(k).symlink_to(S / "replay" / k)
        import evaluate

        s = evaluate.get("legacy6")
        for m in ["AC", "PPO", "RPPO", "DDQN", "AugAC", "AugPPO", "AugRPPO", "AugDDQN"]:
            a = np.load(S / f"replay/results/legacy6/{m}.npz")
            with t.no_grad():
                for i, (lt, act) in enumerate(evaluate.trained(s, m)):
                    np.testing.assert_array_equal(act, a["act"][i])
                    np.testing.assert_allclose(lt, a["lt"][i])
            print(m, i + 1, "legacy weights verified", flush=True)
        os.chdir(B)


if __name__ == "__main__":
    check()
    if "--legacy" in sys.argv:
        legacy()
