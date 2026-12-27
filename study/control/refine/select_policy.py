"""Freeze selection before scoring. No held-out measurements or test series."""

from policy import RESULT, score_pair, values, walk

# isort: split
# Load the replay bootstrap above before importing the parent module.
import csv
import itertools
import json

import numpy as np
from design import suite, surface, training


def stress():
    # Sparse demand, isolated spikes. Independent data for a validation stress test.
    g = np.random.default_rng(537225)
    r = g.uniform(15, 45, (16, 312))
    use = g.random(r.shape) < 0.03
    r[use] = g.uniform(140, 200, use.sum())
    return suite(r.astype("f"), surface())


def select():
    _, v = training(17)
    v.append(stress())
    axes = list(
        itertools.product(
            [1, 2, 4], [0.0, 0.5, 1.0], [0.125, 0.25, 0.5], [0, 40, 60, 80]
        )
    )
    allscores = []
    for s in v:
        e, (i, n, _), H = s
        idx = i[:, None] + np.arange(H)
        u = e.y[idx, n[:, None]].astype(float)
        util = 0.5 * (u[:, :, :, 1] / 200 - u[:, :, :, 0])
        scores = []
        for depth, mix in sorted({x[:2] for x in axes}):
            p = values(s, 4, mix, depth=depth)
            z = np.concatenate(
                [
                    score_pair(p, a, t)[0]
                    for d, m, a, t in axes
                    if (d, m) == (depth, mix)
                ]
            )
            b = walk(s, z, p[2])
            js = util[np.arange(len(i))[None, :, None], np.arange(H), b]
            scores.extend(js.mean((1, 2)).reshape(-1, 3).mean(1))
        allscores.append(scores)
    rows = [
        [d, m, a, t, x, y, z, (x + y + z) / 3]
        for (d, m, a, t), x, y, z in zip(axes, *allscores)
    ]
    with open(RESULT / "validation.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "depth",
                "mix",
                "alpha",
                "threshold",
                "natural",
                "synthetic",
                "sparse",
                "mean",
            ]
        )
        w.writerows(rows)
    rows.sort(key=lambda r: -r[-1])
    for k in [0, 1, 2, 3]:
        for n in sorted({r[k] for r in rows}):
            print(k, n, np.round(next(r for r in rows if r[k] == n), 7))
    d, m, a, t = rows[0][:4]
    cfg = {"eta": 4, "depth": d, "mix": m, "alpha": a, "threshold": t}
    print(cfg)
    (RESULT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    select()
