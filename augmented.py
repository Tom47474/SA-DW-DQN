"""Augmented baselines trained on natural and synthetic workloads."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
import train as tr
from bench import make_env
from simulator import SEEDS, D, H, Replay


def trainenv():
    """Natural train prefix followed by 256 independent 24+96-window paths."""
    e = Replay()
    a, cases, length = make_env("augment")
    e.aug_start = 18 * D + np.unique(cases[0])
    e.aug_horizon = length
    assert length == 96 and len(e.aug_start) == 256
    for name in ("y", "rate", "pred", "fcidx"):
        setattr(e, name, np.concatenate([getattr(e, name)[: 18 * D], getattr(a, name)]))
    return e


def batch(env, start_rng):
    """Reuse the same natural starts, nodes and block sizes as tr.train.
    Start a nonoverlapping PCG64 stream for path and offset when the RNG changes.
    """
    if getattr(env, "_rngref", None) is not start_rng:
        env._rngref = start_rng
        env._aug_rng = np.random.Generator(start_rng.bit_generator.jumped())
    g = env._aug_rng
    ti, n, b = env.cases("train", start_rng, tr.M)
    k = tr.M // 2
    ti[k:] = g.choice(env.aug_start, k) + g.integers(0, env.aug_horizon - H + 1, k)
    return ti, n, b


def metrics(suite, m, net):
    env, cases, horizon = suite
    frames = tr.rollout(env, m, net, cases, horizon)
    # Keep the original reduction order for deterministic checkpoint selection.
    sums = np.zeros(2)
    for frame in frames.transpose(1, 0, 2):
        sums += frame[:, 2:].sum(0, dtype=np.float64)
    l, thr = sums / (len(frames) * horizon)
    return dict(lat=float(l), tps=float(thr), score=float(0.5 * (thr / 200 - l)))


def fit(env, valid, m, seed):
    tic = time.time()

    def validate(model):
        values = {k: metrics(v, m, model) for k, v in valid.items()}
        values["score"] = 0.5 * (values["valid"]["score"] + values["valmix"]["score"])
        return values

    starts = lambda rng: batch(env, rng)
    model, chosen, best, log = tr.fit_policy(env, m, seed, starts, validate)
    t.save(model.state_dict(), "augmodels/%s_%d.pt" % (m, seed))
    Path("auglogs/%s_%d.json" % (m, seed)).write_text(
        json.dumps(dict(chosen=chosen, best=best, history=log), indent=1)
    )
    print(m, seed, chosen, round(best, 6), round(time.time() - tic, 2), flush=True)


if __name__ == "__main__":
    for name in ("augmodels", "auglogs"):
        Path(name).mkdir(exist_ok=True)
    env = trainenv()
    valid = {k: make_env(k) for k in ["valid", "valmix"]}
    for m in sys.argv[1:] or tr.LEARNED:
        for seed in SEEDS:
            fit(env, valid, m, seed)
