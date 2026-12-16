"""Exact finite-horizon bounds on the ORIGINAL empirical replay data.

Run e.g. python bounds.py, or pass --env and --out.
No learning takes place. The oracle is deliberately noncausal and is only
an unattainability check. For every path with a GIVEN previous block size b:
 V[t,b] = max_{c in {b-10,b,b+10}, 10<=c<=200} (r[t,c] + V[t+1,c]).
The first move occurs BEFORE the initial rated window. No wrap or lookahead
beyond each segment is allowed. We run this recursion independently for
r = -L, T and J = (T/200-L)/2. We also report the non-objective measurements
of the recovered paths, using smaller blocks first in ties. These three
optima generally do not occur on the same path.
"""

from pathlib import Path
import argparse, csv, itertools
import numpy as np

HERE = Path(__file__).resolve().parent
START = np.array([4, 9, 14, 19])  # zero-based prev. blocks 50/100/150/200
CHOICES = np.clip(np.arange(20)[:, None] + [-1, 0, 1], 0, 19)
METRICS = ("min_latency", "max_throughput", "max_J")


def rewards(y):
    L, T = y[..., 0], y[..., 1]
    return np.stack([-L, T, (T / 200.0 - L) / 2.0], axis=-1)


def solve(y, starts=START):
    """y: n_traces x horizon x 20 blocks x [latency,throughput]"""
    n, h, k, m = y.shape
    assert (k, m) == (20, 2) and y.dtype == np.float64 and np.isfinite(y).all()
    r = rewards(y)
    v = np.zeros((n, k, 3))
    trace = np.arange(n)[:, None, None]
    goal = np.arange(3)[None, None, :]
    policy = np.empty((n, h, k, 3), dtype=np.uint8)
    for t in range(h - 1, -1, -1):
        u = r[:, t] + v
        opts = u[:, CHOICES, :]
        best = CHOICES[np.arange(k)[None, :, None], opts.argmax(axis=2)]
        v = u[trace, best, goal]
        policy[:, t] = best
    # Recover paths to verify each objective and all constraints independently.
    best = np.broadcast_to(starts[None, :, None], (n, len(starts), 3))
    paired = np.zeros((n, len(starts), 3, 2))
    for t in range(h):
        new = policy[trace, t, best, goal].astype(int)
        assert np.all(np.abs(new - best) <= 1)
        paired += y[trace, t, new, :]
        best = new
    # Distinct paths for each objective. Only diagonal elements are bounds.
    np.testing.assert_allclose(
        rewards(paired).diagonal(axis1=2, axis2=3),
        v[:, starts, :],
        rtol=2e-12,
        atol=1e-10,
    )
    return paired / h


def tiny_check():
    rng = np.random.default_rng(2051)
    y = rng.random((2, 4, 20, 2))
    starts = np.array([0, 2, 11, 19])
    observed = rewards(solve(y, starts)).diagonal(axis1=2, axis2=3)
    for i, j in itertools.product(range(len(y)), range(len(starts))):
        paths = np.clip(
            starts[j] + np.cumsum(list(itertools.product([-1, 0, 1], repeat=4)), 1),
            0,
            19,
        )
        vals = rewards(y[i, np.arange(4)[None, :], paths]).mean(1)
        np.testing.assert_allclose(observed[i, j], vals.max(0), rtol=1e-12, atol=1e-12)


def run(env, out):
    tiny_check()
    with np.load(env) as a:
        nat = a["Y"][24 * 288 : 30 * 288].astype(float)
        burst = a["Y"][30 * 288 + 24 : 30 * 288 + 72].astype(float)
        np.testing.assert_array_equal(
            a["rate"][30 * 288 + 24 : 30 * 288 + 72], np.repeat([40, 160, 40], 16)
        )
    rows = []
    for name, src, ids, h in [
        ("test", nat, [0, 1, 2], 48),
        ("unseen", nat, [3], 48),
        ("burst", burst, [0, 1, 2], 48),
        ("continuous", nat, [0, 1, 2], 1728),
        ("continuous_unseen", nat, [3], 1728),
    ]:
        y = (
            src[:, ids]
            .reshape(-1, h, len(ids), 20, 2)
            .transpose(0, 2, 1, 3, 4)
            .reshape(-1, h, 20, 2)
        )
        oracle = solve(y).mean((0, 1))
        fixed = y.mean((0, 1))
        best_const = rewards(fixed).argmax(0)

        def add(method, kind, b, v):
            L, T = v
            rows.append(
                dict(
                    scenario=name,
                    orderers="-".join(str(2 * i + 3) for i in ids),
                    horizon=h,
                    n_paths=len(y) * 4,
                    method=method,
                    objective=kind,
                    block=b,
                    latency_s=L,
                    throughput_tps=T,
                    J=(T / 200.0 - L) / 2.0,
                )
            )

        for j, key in enumerate(METRICS):
            add("clairvoyant", key, "variable", oracle[j])
            add("best_fixed", key, 10 * (1 + best_const[j]), fixed[best_const[j]])
        for i in range(20):
            add("fixed", "none", 10 * (1 + i), fixed[i])
        print(
            name,
            "oracle L,T,J",
            *[round(x, 8) for x in (oracle[0, 0], oracle[1, 1], rewards(oracle)[2, 2])],
        )
        for i in sorted(set([0, 1, *best_const.tolist()])):
            print(
                "  fixed",
                10 * (1 + i),
                "L,T,J",
                *[round(x, 8) for x in (*fixed[i], rewards(fixed)[i, 2])],
            )
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--env", type=Path, default=HERE / "env.npz")
    arg.add_argument("--out", type=Path, default=HERE / "bounds.csv")
    args = arg.parse_args()
    run(args.env, args.out)
