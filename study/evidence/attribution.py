"""Re-evaluate archived actions and matched trials. No fitting or parameter selection."""

import csv
from collections import defaultdict
import numpy as np

from trials import (
    HERE,
    blind,
    matched,
    walk,
    score_pair,
    metrics,
    save,
    sa,
    history,
)
import sys
from train_matched import REF
from design import SEEDS
from policy import METHOD

sys.path.insert(0, str(REF))
from report import data, surface, paired
from design import DATA

GROUPS = ["step", "periodic", "pulse", "switch"]
CORE = [
    METHOD,
    "NoScene",
    "EqualWeight",
    "NoForecast",
    "NoPrior4",
    "Plan",
    "NoGuard",
    "NoDiff",
]


def main():
    tab = surface(True)
    totals, split, ci, diagnostics, seedrows = [], [], [], [], []
    for ds in ["NewPaths", "Confirm", "Order9", "Confirm9", *DATA]:
        s = data(ds, tab)
        a = blind(s)
        e, (start, n, b0), H = s
        ix, nodes, inv, h = history(a)
        scene = sa.state(a[0], ix, nodes)
        wt = 0.5 - 0.04 * np.tanh((scene[:, 3] * 80 - 30) / 32 + 0.24 * scene[:, 6])
        mask = (h[:, -1] < 60) & (np.median(h[:, 9:12], axis=1) < 130)
        segment = np.arange(len(ix)) % H
        assert not np.any(mask & (segment < 24))
        ar = dict(np.load(REF / "results" / (ds + ".npz")))
        base = ar[METHOD]
        assert np.array_equal(base, walk(a, *score_pair(matched(a, 4), 0.25, 60)))
        fresh = {}
        for k in ["NoPrior4", 16, 20]:
            key = k if isinstance(k, str) else f"eta{k}"
            fresh[key] = walk(a, *score_pair(matched(a, k), 0.25, 60))
        np.savez_compressed(HERE / (ds + ".npz"), **fresh)
        ar.update(fresh)
        cols = np.flatnonzero(np.ptp(scene, axis=0) > 0)
        corr = np.corrcoef(scene[:, cols].T)
        ab = np.abs(np.triu(corr, 1))
        r, c = np.unravel_index(ab.argmax(), ab.shape)
        group = f"{cols[r]}-{cols[c]}"
        diagnostics.append(
            [ds, *np.percentile(wt, [0, 50, 100]), mask.mean(), group, corr[r, c]]
        )
        scores = {}
        for m in CORE + ["eta02", "eta08", "eta12", "eta16", "eta20", "MPC"]:
            z = ar[m]
            per = np.stack([metrics(s, u.astype(int)) for u in z])
            cmp = np.broadcast_to(z, base.shape)
            changed = cmp != base
            motion = np.diff(
                np.concatenate(
                    [
                        np.broadcast_to(b0[None, :, None], (*base.shape[:2], 1)),
                        cmp.astype(int),
                    ],
                    axis=-1,
                ),
                axis=-1,
            )
            assert abs(motion).max() <= 1
            totals.append(
                [
                    ds,
                    m,
                    *per.mean((0, 1)),
                    changed.mean(),
                    motion.astype(bool).sum(2).mean(),
                ]
            )
            for seed, row in zip(SEEDS, per):
                seedrows.append([ds, m, seed, *row.mean(0)])
            if ds in DATA:
                continue
            scores[m] = per[:, :, 2].reshape(len(z), 48, -1).mean(2)
            for g, group in enumerate(GROUPS):
                index = slice(g * 12, (g + 1) * 12)
                j = scores[m][:, index]
                delta = scores[METHOD][:, index] - j
                diff = changed.reshape(3, 48, -1)[:, index]
                split.append(
                    [
                        ds,
                        m,
                        group,
                        j.mean(),
                        delta.mean(),
                        diff.mean(),
                        (delta.mean(0) > 0).sum(),
                    ]
                )
        if scores:
            ci.extend(list(paired(ds, scores)))
        print(ds, flush=True)
    labels = "dataset,method,L,TPS,J,min_share,switch,p95,over1,changed,changes"
    save("totals", labels, totals)
    save("seeds", "dataset,method,seed,L,TPS,J,min_share,switch,p95,over1", seedrows)
    save("shape", "dataset,method,shape,J,delta,different,wins", split)
    save("paired", "dataset,method,difference,lo,hi,wins", ci)
    save("weights", "dataset,min,median,max,guard,feature_pair,r", diagnostics)
    records = defaultdict(list)
    with (REF / "results" / "perturb.csv").open() as f:
        for r in csv.DictReader(f):
            records[r["dataset"], r["kind"], r["level"]].append(
                [float(r[t]) for t in ("J", "changed", "switch", "over1", "p95")]
            )
    save(
        "disturbance",
        "dataset,kind,level,J,changed,switches,over1,p95",
        [[*k, *(np.mean(v, axis=0) * [1, 1, 1728, 1, 1])] for k, v in records.items()],
    )


if __name__ == "__main__":
    main()
