"""Reconstruct the statistics and check prefix invariance, constraints and baseline identity."""

import csv
from types import SimpleNamespace

import numpy as np

from diagnostics_refine import decision
from report import METHOD, RESULT, SUITES, blind, data, paired, run, save

# isort: split
# Load the replay bootstrap above before importing the parent module.
from design import DATA, out, path, setmodel, surface
from evaluate_control import CORE, act, metrics


def records(name):
    return list(csv.DictReader(open(RESULT / (name + ".csv"))))


def verify():
    rows = records("summary")
    assert len(rows) == len({(r["dataset"], r["method"]) for r in rows})
    tab = surface(True)
    for ds in SUITES:
        s = data(ds, tab)
        e, (i, n, b), H = s
        # The static replay model has no previous-window backlog.
        assert np.all(e.y[..., 1] <= e.rate[:, None, None])
        idx = i[:, None] + np.arange(H)
        loads = e.rate[idx].astype(float)
        u = loads.astype(int)
        z = np.load(RESULT / f"{ds}.npz")
        assert sorted(z.files) == sorted(
            r["method"] for r in rows if r["dataset"] == ds
        )
        if not ds.startswith("Confirm"):
            with np.load(out / f"{ds}.npz") as orig:
                for m in CORE[:-1] + ["Down", METHOD]:
                    np.testing.assert_array_equal(
                        z["Original" if m == METHOD else m], orig[m]
                    )
        if ds == "BTCUSDT":
            assert (z[METHOD] == z["Down"]).all()
        if ds in DATA:
            raw = path(ds)[-1752:]
            for j in [0, 2, 23, 24, 75, 117, 600, 1634]:
                for k in [0, 5, 11]:
                    hist = raw[max(0, 24 + j - 48) : 24 + j]
                    prev = b[k] if j == 0 else int(z[METHOD][0, k, j - 1])
                    assert decision(hist, METHOD, n[k], prev) == z[METHOD][0, k, j], (
                        ds,
                        k,
                        j,
                    )
        if ds == "NewPaths":
            t = blind(s)
            j = 33
            before = run(t, METHOD)
            np.testing.assert_array_equal(before, z[METHOD])
            for start in np.unique(i):
                # Change all observations after the last allowed input to decision j.
                t[0].rate[start + j : start + H] = 20
                t[0].pred[start + j : start + H] = 80
            np.testing.assert_array_equal(
                before[:, :, : j + 1], run(t, METHOD)[:, :, : j + 1]
            )
        for r in rows:
            if r["dataset"] != ds:
                continue
            a = z[r["method"]].astype(int)
            assert a.shape[1:] == loads.shape and a.min() >= 0 and a.max() < 20
            shift = np.diff(
                a, axis=2, prepend=np.broadcast_to(b[None, :, None], (*a.shape[:2], 1))
            )
            assert abs(shift).max() <= 1
            lo = tab[u, n[:, None], a].astype(float)
            hi = tab[np.minimum(200, u + 1), n[:, None], a].astype(float)
            y = lo + (loads - u)[None, :, :, None] * (hi - lo)
            # Rebuild the bound independently of the evaluation grid.
            y[..., 1] = np.minimum(y[..., 1], loads[None, :, :])
            l, p = y.mean((0, 1, 2))
            np.testing.assert_allclose(
                [l, p, 0.5 * (p / 200 - l), (a == 0).mean(), (shift != 0).mean()],
                [float(r[k]) for k in ["L", "TPS", "J", "min_share", "switch"]],
                rtol=1e-7,
                atol=1e-6,
            )
        print(ds, len(z.files), "settings verified", flush=True)
    print(
        len(rows),
        "rows. Baseline arrays, boundaries, sampled online actions and suffix check passed.",
    )


def match():
    summaries = []
    intervals = []
    for ds in ["Order9", "Confirm9"]:
        s = data(ds, surface(True))
        e, (_i, _n, _b), H = s
        v = setmodel()
        v[:, 3] = np.median(v[:, :3], axis=1)
        scores = {}
        actions = {}
        z = np.load(RESULT / f"{ds}.npz")
        for m in [METHOD, "MPC", "LearningChain"]:
            a = (
                z[m]
                if m == METHOD
                else act(
                    (
                        SimpleNamespace(rate=e.rate, pred=e.pred, y=np.zeros_like(e.y)),
                        s[1],
                        H,
                    ),
                    m,
                    17,
                    None,
                )[None]
            )
            actions[m] = a.astype("uint8")
            u = np.stack([metrics(s, x.astype(int)) for x in a])
            scores[m] = u[:, :, 2].reshape(len(a), 48, -1).mean(2)
            summaries.append([ds, m, *u.mean((0, 1))[:3]])
        intervals.extend(paired(ds, scores))
        np.savez_compressed(RESULT / (ds + "_median.npz"), **actions)
    save("median", "dataset,method,L,TPS,J", summaries)
    save("median_paired", "dataset,method,dJ,low,high,wins", intervals)
    setmodel()


if __name__ == "__main__":
    import sys

    verify()
    if "--median" in sys.argv:
        match()
