"""A second replay protocol with non-overlapping HFBTP records."""

import csv
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as t

B = Path(__file__).resolve().parent
S = B.parent
sys.path.insert(0, str(S.parent))
origin = Path.cwd()
os.chdir(S / "replay")
import bench
import forecast
import sa_dw_dqn as sa

forecast.WEIGHTS = S / "replay/cfad.pt"
os.chdir(origin)
t.set_num_threads(1)
out = B / "archive"
out.mkdir(exist_ok=True)
SEEDS = [17, 29, 43]
DATA = ["Reserve", "BTCUSDT", "Mempool"]


def write(name, fields, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split(","))
        w.writerows(rows)


def build():
    sys.path.insert(0, str(S / "regression"))
    from cooperative import KFold, combine, experts

    file = S / "inputs/HFBTP.csv"
    if not file.exists():
        file = S.parent / "data/HFBTP.csv"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "f70fad156d595310913b7a4a219bd60fddfcd2f26106f16295d114e4aa49f899"
    )
    a = np.loadtxt(file, delimiter=",", skiprows=1)
    rows = []
    fit = []
    grid = np.arange(10, 201, 5)
    for i, n in enumerate([3, 5, 7, 9]):
        for b in range(10, 201, 10):
            ids = np.flatnonzero((a[:, 2] == n) & (a[:, 1] == b))
            ids = ids[a[ids, 0].argsort()]
            assert len(np.unique(a[ids, 0])) == 39
            for k, j in enumerate(ids):
                role = "novel" if n == 9 else "hold" if k % 2 else "train"
                rows.append([j, role, n, b, k])
                if role == "train":
                    fit.append(j)
    write("partition.csv", "zero_based_index,role,n,b,rank", rows)
    X = a[fit, :3]
    Q = (
        np.array(np.meshgrid(grid, np.arange(10, 201, 10), [3, 5, 7], indexing="ij"))
        .reshape(3, -1)
        .T
    )
    bank = []
    for j, N in enumerate([9, 14]):
        y = a[fit, 4 - j]
        p = experts(X, y, Q, 17, j)[0][:, :N]
        cv = np.zeros((len(y), N))
        for tr, va in KFold(4, shuffle=True, random_state=17).split(X):
            cv[va] = experts(X[tr], y[tr], X[va], 17, j)[0][:, :N]
        c = combine(X, y, cv, Q, p)
        bank.append([c[["local_16_0.1", "error_3.0_1.0_6"][j]], c["equal"]])
    np.savez_compressed(
        out / "estimates.npz",
        grid=grid,
        pred=np.stack(bank, -1).reshape(2, 39, 20, 3, 2).transpose(0, 1, 3, 2, 4),
    )


def surface(test=False):
    file = S / "inputs/HFBTP.csv"
    if not file.exists():
        file = S.parent / "data/HFBTP.csv"
    a = np.loadtxt(file, delimiter=",", skiprows=1)
    ids = [
        int(i[0])
        for i in list(csv.reader(open(out / "partition.csv")))[1:]
        if i[1] in (["hold", "novel"] if test else ["train"])
    ]
    a = a[ids]
    v = np.zeros((201, 4, 20, 2), "f")
    for i, n in enumerate([3, 5, 7, 9] if test else [3, 5, 7]):
        for b in range(20):
            m = a[(a[:, 1] == 10 * (b + 1)) & (a[:, 2] == n)]
            for j in range(2):
                v[:, i, b, j] = np.interp(np.arange(201), m[:, 0], m[:, 4 - j])
    if not test:
        v[:, 3] = v[:, :3].mean(1)
    return v


def setmodel(kind="coop"):
    if kind == "slice":
        v = surface()
    else:
        p = np.load(out / "estimates.npz")
        z = p["pred"][int(kind == "equal")]
        v = np.zeros((201, 4, 20, 2), "f")
        for i, b, j in np.ndindex(3, 20, 2):
            v[:, i, b, j] = np.interp(np.arange(201), p["grid"], z[:, i, b, j])
        v[:, 3] = v[:, :3].mean(1)
    v[:, :, :, 1] /= 200
    sa.calibration = lambda: v
    return v


def lookup(tab, r):
    a = r.astype(int)
    return (
        tab[a]
        + (tab[np.minimum(a + 1, 200)] - tab[a])
        * (r - a).astype("f")[:, None, None, None]
    )


def path(ds):
    a = np.loadtxt(
        S / "inputs" / (ds + "_5min.csv"), delimiter=",", skiprows=1, usecols=4
    )
    l, h = np.percentile(a[:5184], [1, 99])
    return (15 + 170 * np.clip((a - l) / (h - l), 0, 1)).astype("f")


def env(v, tab):
    return SimpleNamespace(
        rate=v.ravel(),
        pred=forecast.predict(v).clip(10, 200).ravel(),
        y=lookup(tab, v.ravel()),
    )


def suite(v, tab, nine=False):
    a = np.arange(len(v)) * v.shape[1] + 24
    return (
        env(v, tab),
        np.array(
            np.meshgrid(a, [3] if nine else [0, 1, 2], [4, 9, 14, 19], indexing="ij")
        ).reshape(3, -1),
        v.shape[1] - 24,
    )


def training(seed):
    tab = surface()
    setmodel()
    r = path("Reserve")
    s = [suite(r[None, 5160:6912], tab), suite(bench.workloads(219486, 4, 96), tab)]
    e = env(bench.workloads(742331, 64, 96), tab)
    nat = env(r[None, :5184], tab)
    for key in ["rate", "pred", "y"]:
        setattr(e, key, np.concatenate([getattr(nat, key), getattr(e, key)]))
    e.aug_horizon = 96
    e.aug_start = 5184 + np.arange(256) * 120 + 24
    e.cases = lambda split, g, m: (
        g.integers(24, 5184 - 48 + 1, m),
        g.integers(0, 3, m),
        g.choice([4, 9, 14, 19], m),
    )
    return e, s


def schedule(e, seed):
    g = np.random.default_rng(seed + 987)
    tr = np.concatenate([np.array(sa.batch(e, g)) for _ in range(40)], axis=1)
    return tr


def cache(s):
    x, q, inv = sa.prepare_policy(s, sa.chosen)
    return x, q, inv


def fit_sa(seed, name):
    e, v = training(seed)
    os.chdir(out)
    Path("fit").mkdir(exist_ok=True)
    m = name
    if name.startswith("eta"):
        c = list(sa.cfg)
        c[2] = float(name[3:]) / 100
        sa.TRIALS[sa.chosen] = (tuple(c), 4, 12.0, 0.20)
        m = sa.chosen
        (out / name).mkdir(exist_ok=True)
        os.chdir(out / name)
        Path("fit").mkdir(exist_ok=True)
    sa.fit_multistep(e, v, [sa.prepare_policy(s, m) for s in v], m, seed)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        build()
    else:
        fit_sa(int(sys.argv[2]), sys.argv[1])
