"""Use the two original validation sequences only. Save all candidates."""

from policy import RESULT, score_pair, values, walk

# isort: split
# Load the replay bootstrap above before importing the parent module.
import csv
import itertools

import numpy as np
from design import training


def select():
    _, v = training(17)
    # Keep the reward amplitude matched to all archived ablations.
    axes = list(
        itertools.product(
            [0.0, 0.25, 0.5, 0.75, 1.0], [0.125, 0.25, 0.5, 0.75, 1.0], [0, 40, 60, 80]
        )
    )
    allscores = []
    for s in v:
        e, (i, n, _), H = s
        idx = i[:, None] + np.arange(H)
        u = e.y[idx, n[:, None]].astype(float)
        util = 0.5 * (u[:, :, :, 1] / 200 - u[:, :, :, 0])
        scores = []
        for mix in sorted({x[0] for x in axes}):
            p = values(s, 4, mix, "Pilot")
            z = np.concatenate(
                [score_pair(p, a, t, True)[0] for m, a, t in axes if m == mix]
            )
            b = walk(s, z, p[2])
            js = util[np.arange(len(i))[None, :, None], np.arange(H), b]
            scores.extend(js.mean((1, 2)).reshape(-1, 3).mean(1))
        allscores.append(scores)
    rows = [[m, a, t, x, y, (x + y) / 2] for (m, a, t), x, y in zip(axes, *allscores)]
    with open(RESULT / "pilot.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mix", "alpha", "threshold", "natural", "synthetic", "mean"])
        w.writerows(rows)
    rows.sort(key=lambda r: -r[-1])
    print("top", rows[:4])
    for m in [0, 0.25, 0.5, 0.75, 1]:
        print("mix", next(r for r in rows if r[0] == m))


if __name__ == "__main__":
    select()
