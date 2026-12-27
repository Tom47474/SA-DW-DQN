"""Controls using matched feedback: frozen logs and full calibration."""

import copy
import json
import sys
import time

import numpy as np
import torch as t
from sklearn.ensemble import RandomForestRegressor
from torch import nn
from torch.nn import functional as F

from agents import Agent, D, G, features, prep, quality, rollout
from design import SEEDS, cache, out, sa, schedule, training

OFF = ["IQL", "XQL", "AdaChain"]
ALL = ["AllDDQN", "AllMINTO", "AllZero"]


def mlp(k):
    return nn.Sequential(
        nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, k)
    )


def logged(e, seed):
    g = np.random.default_rng(seed + 555)
    i, n, b = schedule(e, seed)
    ix = i[:, None] + np.arange(-1, 48)
    x, q = sa.policy_state(e, ix.ravel(), n.repeat(49), sa.chosen)
    x = x.reshape(-1, 49, 55)
    q = q.reshape(-1, 49, 20)
    rows = []
    for k in range(48):
        st = features(x[:, k], b)
        a = np.where(
            g.random(len(i)) < 0.5,
            g.integers(3, size=len(i)),
            q[np.arange(len(i))[:, None], k, sa.NB[b]].argmax(1),
        )
        b = sa.NB[b, a]
        y = e.y[i + k, n, b]
        rows.append((st, a, 5 * (y[:, 1] / 200 - y[:, 0]), features(x[:, k + 1], b)))
    return [
        t.from_numpy(np.stack(z, 1).reshape(46080, *z[0].shape[1:])) for z in zip(*rows)
    ]


def fitlog(m, seed):
    t.manual_seed(seed)
    e, v = training(seed)
    vc = [prep(s) for s in v]
    x, a, r, nx = logged(e, seed)
    policy = Agent("RLChain")
    q1, q2, V = mlp(3), mlp(3), mlp(1)
    q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    opt = t.optim.Adam(nn.ModuleList([q1, q2, V, policy]).parameters(), lr=0.0006)
    log = []
    best = -np.inf
    tic = time.monotonic()
    for j in range(1920):
        ix = t.randint(len(r), (128,))
        h = x[ix]
        ac = a[ix]
        if m != "AdaChain":
            k = t.arange(len(ix))
            y = r[ix] + G * (ix % 48 != 47) * V(nx[ix]).detach().flatten()
            loss = sum((q(h)[k, ac] - y).square().mean() for q in [q1, q2])
            d = t.minimum(q1t(h), q2t(h)).detach()[k, ac] - V(h).flatten()
            if m == "IQL":
                loss = loss + (t.where(d > 0, 0.7, 0.3) * d.square()).mean()
            else:
                z = (d / 1.0).clamp(max=6)
                loss = loss + (z.exp() - z - 1).mean()
            loss = (
                loss
                + (
                    F.cross_entropy(policy(h), ac, reduction="none")
                    * (d.detach() * 2).exp().clamp(max=100)
                ).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            for net, dst in [(q1, q1t), (q2, q2t)]:
                for src, to in zip(net.parameters(), dst.parameters()):
                    to.data.lerp_(src.data, 0.01)
        if (j + 1) % 192 == 0:
            if m == "AdaChain":
                # Refit on successive windows of logged actions. Frozen at test.
                stop = (j + 1) * 24
                sel = np.random.default_rng(seed + j).integers(
                    max(0, stop - 11520), stop, stop - max(0, stop - 11520)
                )
                rf = RandomForestRegressor(
                    n_estimators=100, max_depth=5, random_state=seed
                )
                rf.fit(rfdata(x.numpy()[sel], a.numpy()[sel]), r.numpy()[sel])
            scores = [
                quality(
                    s, forest(rf, s, c) if m == "AdaChain" else rollout(policy, s, c)
                )
                for s, c in zip(v, vc)
            ]
            score = float(np.mean(scores))
            log.append([j + 1, *scores, score])
            if score > best:
                best = score
                pick = j + 1
                if m == "AdaChain":
                    # Save sampled indices, not a serialized executable pickle.
                    np.save(out / "fit" / f"{m}_{seed}.npy", sel)
                else:
                    t.save(policy.state_dict(), out / "fit" / f"{m}_{seed}.pt")
    (out / "fit" / f"{m}_{seed}.json").write_text(
        json.dumps(dict(step=pick, checks=log, wall_s=time.monotonic() - tic))
    )
    print(m, seed, best, flush=True)


def rfdata(x, a):
    return np.c_[x[:, :15], x[:, 55], a, x[np.arange(len(x)), 56 + a]]


def loadrf(seed):
    e, _ = training(seed)
    x, a, r, _ = logged(e, seed)
    sel = np.load(out / "fit" / f"AdaChain_{seed}.npy")
    return RandomForestRegressor(n_estimators=100, max_depth=5, random_state=seed).fit(
        rfdata(x.numpy()[sel], a.numpy()[sel]), r.numpy()[sel]
    )


def forest(rf, s, X):
    # Enumerate possible current capacities in batches before the causal walk.
    Y = np.empty((*X.shape[:2], 20), int)
    for b in range(20):
        h = features(X.reshape(-1, 55), np.full(X.shape[0] * X.shape[1], b))
        p = rf.predict(
            np.vstack([rfdata(h, np.full(len(h), a)) for a in range(3)])
        ).reshape(3, *X.shape[:2])
        Y[:, :, b] = sa.NB[b, p.argmax(0)]
    b = s[1][2]
    rows = []
    for y in Y:
        b = y[np.arange(len(b)), b]
        rows.append(b)
    return np.stack(rows, 1)


def full(m, seed):
    t.manual_seed(seed)
    g = np.random.default_rng(seed)
    e, v = training(seed)
    vc = [cache(s) for s in v]
    x, q, nx, nq, r, left = sa.samples(e, seed, sa.chosen)
    # One-step terminal mask and bootstrap at the next decision.
    i, n, _ = schedule(e, seed)
    ix = (i[:, None] + np.arange(48)).ravel()
    nx, nq = map(t.from_numpy, sa.policy_state(e, ix, n.repeat(48), sa.chosen))
    if m == "AllZero":
        q = q * 0
        nq = nq * 0
        vc = [(a, b * 0, c) for a, b, c in vc]
    net = sa.Residual()
    tg = copy.deepcopy(net)
    opt = t.optim.AdamW(net.parameters(), lr=0.0015)
    log = []
    best = -np.inf
    tic = time.monotonic()
    for step in range(1, 1921):
        j = t.from_numpy(g.integers(len(x), size=128))
        with t.no_grad():
            u = (nq[j] + tg(nx[j]))[:, sa.NT]
            o = (nq[j] + net(nx[j]))[:, sa.NT]
            boot = (
                t.minimum(u, o).amax(2)
                if m == "AllMINTO"
                else u.gather(2, o.argmax(2, keepdim=True)).squeeze(-1)
            )
            y = sa.shapeq(r[j] + G * (left[j, None] > 1) * boot)
        sa.update(opt, (q[j] + net(x[j]) - y).square().mean(), net)
        if step % 80 == 0:
            tg.load_state_dict(net.state_dict())
        if step % 192 == 0:
            scores = sa.val(v, vc, net, 0.25 if m != "AllZero" else 1.0)
            log.append([step, *scores])
            if scores[-1] > best:
                best = scores[-1]
                pick = step
                t.save(net.state_dict(), out / "fit" / f"{m}_{seed}.pt")
    (out / "fit" / f"{m}_{seed}.json").write_text(
        json.dumps(dict(step=pick, checks=log, wall_s=time.monotonic() - tic))
    )
    print(m, seed, best, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        (full if sys.argv[1] in ALL else fitlog)(sys.argv[1], seed)
