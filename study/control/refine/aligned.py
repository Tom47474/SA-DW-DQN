"""Train with the same projected prior in the four-step Double-Q target and at decision time."""

import copy
import json
import sys

import numpy as np
import torch as t

from policy import ETA, METHOD, RESULT, project, score_pair, table, values, walk

# isort: split
# Load the replay bootstrap above before importing the parent module.
from design import SEEDS, sa, schedule, training

from select_policy import stress

FIT = RESULT / "fit"
FIT.mkdir(exist_ok=True)
cfg = json.loads((RESULT / "config.json").read_text())


def features(e, ix, n, mode):
    sa.calibration = lambda: table(0, "coop")
    x, _ = sa.policy_state(e, ix, n, mode)
    v = table(cfg["mix"], "coop")
    sa.calibration = lambda: v
    return x, project(e, ix, n, mode, cfg["depth"])


def train(name, seed):
    eta = next((k for k, v in ETA.items() if v == name), 4)
    mode = name if name in sa.ABL else METHOD
    old = sa.TRIALS[mode]
    a = list(old[0])
    a[2] = eta / 100
    sa.TRIALS[mode] = (tuple(a), *old[1:])
    t.manual_seed(seed)
    g = np.random.default_rng(seed)
    e, v = training(seed)
    i, n, _ = schedule(e, seed)
    ix = (i[:, None] + np.arange(48)).ravel()
    n = n.repeat(48)
    left = np.tile(np.arange(48, 0, -1), len(i))
    k = 1 if name.startswith("All") else 4
    x, q = features(e, ix - 1, n, mode)
    nx, nq = features(e, ix + np.minimum(left, k) - 1, n, mode)
    f = sa.state(e, ix - 1, n)
    wt = 0.5 - a[2] * np.tanh((f[:, 3] * 80 - 30) / 32 + 0.24 * f[:, 6])
    y = e.y[ix, n]
    r = (1 - wt[:, None]) * y[:, :, 1] / 200 - wt[:, None] * y[:, :, 0]
    caches = []
    for s in v:
        eng, (st, node, _), H = s
        un, inv = np.unique(np.c_[st, node], axis=0, return_inverse=True)
        h, p = features(
            eng, (un[:, 0, None] + np.arange(H) - 1).ravel(), un[:, 1].repeat(H), mode
        )
        caches.append((t.from_numpy(h), p * 0 if name == "AllZero" else p, inv))
    if name == "AllZero":
        q *= 0
        nq *= 0
    x, q, nx, nq, r, left = map(t.from_numpy, (x, q, nx, nq, r, left))
    net = sa.Residual()
    tg = copy.deepcopy(net)
    opt = t.optim.AdamW(net.parameters(), lr=0.0015)
    log = []
    best = -np.inf
    alpha = 1.0 if name == "AllZero" else cfg["alpha"]
    for step in range(1, 1921):
        j = t.from_numpy(g.integers(len(x), size=128))
        with t.no_grad():
            o = (nq[j] + net(nx[j]))[:, sa.NT]
            u = (nq[j] + tg(nx[j]))[:, sa.NT]
            boot = (
                t.minimum(o, u).amax(2)
                if name == "AllMINTO"
                else u.gather(2, o.argmax(2, keepdim=True)).squeeze(-1)
            )
            z = boot * (left[j, None] > k)
            for b in reversed(range(k)):
                y = sa.shapeq(r[j + (left[j] - 1).clamp(max=b)] + a[3] * z)
                if b:
                    z = t.where(left[j, None] > b, sa.maxadj(y), z)
        pred = q[j] + net(x[j])
        loss = sa.difference_loss(pred, y, mode, 0 if k == 1 else old[2])
        sa.update(opt, loss, net)
        if step % 80 == 0:
            tg.load_state_dict(net.state_dict())
        if step % 192 == 0:
            stats = sa.val(v, caches, net, alpha)
            log.append([step, *stats])
            if stats[-1] > best:
                best = stats[-1]
                pick = step
                state = copy.deepcopy(net.state_dict())
    sa.TRIALS[mode] = old
    t.save(state, FIT / f"{name}_{seed}.pt")
    (FIT / f"{name}_{seed}.json").write_text(json.dumps({"step": pick, "checks": log}))
    print(name, seed, pick, best, flush=True)


def compare():
    _, v = training(17)
    v.append(stress())
    runs = {}
    for label in ["archived", "aligned"]:
        scores = []
        for s in v:
            e, (i, n, _), H = s
            pair = values(
                s, 4, cfg["mix"], depth=cfg["depth"], aligned=label == "aligned"
            )
            b = walk(s, *score_pair(pair, cfg["alpha"], cfg["threshold"]))
            l, p = (
                e.y[i[:, None] + np.arange(H), n[:, None], b]
                .astype(float)
                .mean((0, 1, 2))
            )
            scores.append(0.5 * (p / 200 - l))
        runs[label] = scores + [np.mean(scores)]
    print(runs)
    (RESULT / "fit_choice.json").write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        if m == "compare":
            compare()
        else:
            for seed in SEEDS:
                train(m, seed)
