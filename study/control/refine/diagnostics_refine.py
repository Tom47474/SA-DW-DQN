"""Noisy and delayed observations. y is accessible only to the scorer."""

import platform
import time
from types import SimpleNamespace

import numpy as np
import torch

from report import METHOD, RESULT, data, run, save

# isort: split
# Load the replay bootstrap above before importing the parent module.
from design import DATA, SEEDS, forecast, path, sa, setmodel, suite, surface
from evaluate_control import fields, metrics


def perturb():
    tab = surface(True)
    rows = []
    for ds in DATA:
        s = data(ds, tab)
        base = np.load(RESULT / (ds + ".npz"))[METHOD]
        raw = path(ds)[None, -1752:]
        z = np.random.default_rng(2026).normal(size=raw.shape)
        for kind, levels in [
            ("noise", [0, 0.05, 0.1, 0.2, 0.3]),
            ("bias", [-0.2, -0.1, 0.1, 0.2]),
            ("lag", [1, 2, 3]),
        ]:
            for v in levels:
                a = (
                    np.pad(raw, ((0, 0), (v, 0)), mode="edge")[:, : raw.shape[1]]
                    if kind == "lag"
                    else raw * (1 + v * (z if kind == "noise" else 1))
                )
                a = a.clip(10, 200).astype("f")
                obs = suite(a, np.zeros_like(tab))
                b = run(obs, METHOD)
                if not v:
                    np.testing.assert_array_equal(b, base)
                for seed, x, y in zip(SEEDS, b, base):
                    rows.append(
                        [
                            ds,
                            kind,
                            v,
                            METHOD,
                            seed,
                            (x != y).mean(),
                            *metrics(s, x.astype(int)).mean(0),
                        ]
                    )
    save("perturb", "dataset,kind,level,method,seed,changed," + fields, rows)


def decision(raw, method, node=1, b=9):
    # node and b are zero-based as in the action archive.
    p = forecast.predict(raw[None, -24:])[0, -1].clip(10, 200)
    pred = np.zeros_like(raw)
    pred[-1] = p
    e = SimpleNamespace(pred=pred, rate=raw, prefix=len(raw))
    if method == "MPC":
        q = sa.features(
            e, np.array([len(raw) - 1]), np.array([node]), tuple(sa.config["mpc"])
        )[1]
        return int(sa.NB[b, q[0, sa.NB[b]].argmax()])
    return int(
        run((e, np.array([[len(raw)], [node], [b]]), 1), METHOD, seeds=(17,))[0, 0, 0]
    )


def timing():
    rows = []
    setmodel()
    for ds in DATA:
        raw = path(ds)[-1752:]
        for m in [METHOD, "MPC"]:
            for j in range(325):
                start = time.perf_counter_ns()
                b = decision(raw[j : j + 48], m)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if j >= 25:
                    rows.append([ds, m, j - 25, b - 9, elapsed])
    save("timing", "dataset,method,index,move,ms", rows)
    (RESULT / "platform.txt").write_text(
        f"{platform.system()} {platform.machine()} / Python {platform.python_version()} / torch {torch.__version__} / numpy {np.__version__}\n"
    )
    for m in [METHOD, "MPC"]:
        print(m, np.percentile([x[-1] for x in rows if x[1] == m], [50, 95]))


if __name__ == "__main__":
    perturb()
    timing()
