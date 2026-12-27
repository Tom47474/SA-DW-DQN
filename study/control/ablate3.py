"""Retrain selected CFAD configurations; no validation search over ablations."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

B = Path(__file__).resolve().parent
S = B.parent
sys.path.insert(0, str(S / "cfad"))
import train as tr

out = B / "archive" / "chapter3"
out.mkdir(exist_ok=True, parents=True)
base = tr.prepare


class IdentityGate(nn.Module):
    def forward(self, x):
        # sigmoid(0) * 2 = 1; implemented by doubling the distribution branch.
        return torch.zeros_like(x[..., : x.shape[-1] // 2])


def setup(*args):
    m, *rest = base(*args)
    if mode == "single":
        with torch.no_grad():
            m.pool[:] = m.pool[:5].clone().repeat(4, 1)
    if mode == "ungated":
        m.gate = IdentityGate()
        m.distribute.register_forward_hook(lambda module, input, output: 2 * output)
    return m, *rest


def run():
    global mode
    tr.prepare = setup
    rows = []
    for ds in tr.DATA:
        cfg = json.loads((tr.BASE / "selection.json").read_text())[ds]["config"]
        for mode in ("full", "single", "ungated"):
            folder = out / mode
            folder.mkdir(exist_ok=True)
            for seed in tr.SEEDS:
                tag = f"{ds}_{cfg}_{seed}"
                if mode != "full":
                    tr.fit(ds, cfg, seed, folder)
                else:
                    folder = tr.BASE / "validation"
                m, z, x, n, mu, sd, _ = setup(ds, cfg, seed, True)
                m.load_state_dict(torch.load(folder / (tag + ".pt"), weights_only=True))
                pred = tr.forecast(m, z[n - 48 :, :48], mu, sd)
                err = (
                    pred - np.lib.stride_tricks.sliding_window_view(x[n:], 6)
                ) / np.ptp(x[:5184])
                np.savez_compressed(out / f"{ds}_{mode}_{seed}.npz", pred=pred)
                rows.append(
                    [ds, mode, seed, np.abs(err).mean(), np.mean(err**2) ** 0.5]
                )
    with open(out / "six.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["data", "setting", "seed", "mae", "rmse"])
        w.writerows(rows)


def fusion():
    sys.path.insert(0, str(S / "regression"))
    from cooperative import KFold, combine, data, experts, relative_scores

    X, Y, _, tr, _, te = data("BPD1")
    x, y, q = X[tr], Y[tr, 0], X[te]
    rows = []
    for seed in [17, 29, 43]:
        p = experts(x, y, q, seed, 0)[0]
        cv = np.empty((len(x), 9))
        for a, b in KFold(4, shuffle=True, random_state=seed).split(x):
            cv[b] = experts(x[a], y[a], x[b], seed, 0)[0][:, :9]
        pred = combine(x, y, cv, q, p[:, :9])
        for m in ["equal", "error_3.0_1.0_6"]:
            for a in [0, 0.45]:
                z = (1 - a) * pred[m] + a * np.median(p, 1)
                if m != "equal" and a:
                    np.testing.assert_allclose(
                        z,
                        np.load(
                            S
                            / f"regression/results/BPD1/Cooperative/latency_{seed}.npz"
                        )["test"],
                    )
                np.savez_compressed(out / f"BPD1_{m}_{a}_{seed}.npz", pred=z)
                rows.append([m, a, seed, *relative_scores(Y[te, 0], z[:, None])[0]])
    with open(out / "fusion.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["fusion", "median", "seed", "mae", "rmse", "mape"])
        w.writerows(rows)


if __name__ == "__main__":
    run()
    fusion()
