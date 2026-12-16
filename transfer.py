"""Secondary topology-transfer study. The first protocol and its test are closed.
Tune only on valmix using imperfect mean predictions that omit the current node count.
The neural network already learned all three source configurations; this is a stress test
of calibration mismatch, not true leave-one-configuration-out training.
"""

import sys, csv, json
from pathlib import Path
import numpy as np
import torch as t
from evaluate import static, save, check, custom, trained, ALIASES
from simulator import Replay, SEEDS, F
from bench import make_env
from sa_dw_dqn import (
    NB,
    ABL,
    calibration,
    prepare_policy,
    chosen,
    config,
    model,
    Residual,
    measure,
)
from bench import workloads
from forecast import predict
from simulator import surface

TARGET_SEED = 90852162
DIR = Path("transfer")
DIR.mkdir(exist_ok=True)


def build_target():
    env = Replay()
    v = workloads(TARGET_SEED, 24, 288)
    env.rate = v.ravel()
    env.pred = predict(v).clip(10, 200).ravel()
    env.y = surface(env.rate)
    env.fcidx = np.rint((env.pred - 10) / 5).astype(int).clip(0, 38)
    starts = np.arange(len(v)) * 312 + 24
    cases = np.array(np.meshgrid(starts, [3], [4, 9, 14, 19], indexing="ij")).reshape(
        3, -1
    )
    return env, cases, 288


@t.no_grad()
def cache(suite, validate):
    e, (s, n, b), h = suite
    table = calibration()
    old = table.copy()
    if validate:
        for i in range(3):
            table[:, i] = old[:, [j for j in range(3) if i != j]].mean(1)
    ca = prepare_policy(suite, chosen)
    # For a measured feedback at t, compute the actual minus model-predicted utility.
    # Same-window feedback is added to memory only AFTER committing the action.
    ts = (s[:, None] + np.arange(h)).ravel()
    p = model(e.rate[ts], n.repeat(h)).reshape(len(s), h, 20, 2)
    table[:] = old
    vs = []
    for seed in SEEDS:
        net = Residual()
        net.load_state_dict(t.load(f"fit/{chosen}_{seed}.pt", weights_only=True))
        net.eval()
        q = ca[1] + config["alpha"] * net(ca[0]).numpy()
        vs.append(q.reshape(-1, h, 20)[ca[2]])
    return np.stack(vs), 0.5 * (p[..., 1] - p[..., 0])


def play(suite, cache, width, weight, bonus):
    e, (s, n, b), h = suite
    values, p = cache
    count = len(values)
    ids = np.tile(np.arange(len(s)), count)
    a = np.arange(len(ids))
    block = b[ids].copy()
    qs = values.reshape(len(a), h, 20)
    sums = np.zeros((len(a), 20, 21), F)
    support = np.zeros_like(sums)
    out = np.empty((len(a), h, 4), F)
    grid = np.arange(0, 201, 10, dtype=F)
    for k in range(h):
        idx = s[ids] + k
        opts = NB[block]
        r = e.rate[idx - 1]
        level = np.rint(r / 10).astype(int)
        cnt = support[a[:, None], opts, level[:, None]]
        adj = sums[a[:, None], opts, level[:, None]] / (cnt + 0.5)
        act = qs[a[:, None], k, opts] + weight * adj + bonus / np.sqrt(1.0 + cnt)
        block = opts[a, act.argmax(1)]
        observed = e.y[idx, n[ids], block]
        out[:, k, 0] = e.rate[idx]
        out[:, k, 1] = 10 * (block + 1)
        out[:, k, 2:] = observed
        error = 0.5 * (observed[:, 1] / 200 - observed[:, 0]) - p[ids, k, block]
        kern = np.exp(-0.5 * ((e.rate[idx, None] - grid[None, :]) / width) ** 2)
        support[a, block] += kern
        sums[a, block] += kern * error[:, None]
    return out.reshape(count, len(s), h, 4)


def select():
    suite = make_env("valmix")
    ca = cache(suite, True)
    rows = []
    for width in [6.0, 14.0, 26.0]:
        for weight in [0.12, 0.25, 0.45]:
            for bonus in [0.0, 0.02, 0.05, 0.10]:
                path = play(suite, ca, width, weight, bonus)
                r = np.array([measure(a) for a in path]).mean(0)
                rows.append([width, weight, bonus, *r])
    ref = play(suite, ca, 14.0, 0.0, 0.0)
    rows.append([14.0, 0.0, 0.0, *np.mean([measure(a) for a in ref], axis=0)])
    rows.sort(key=lambda a: -a[-1])
    with open(DIR / "validation.csv", "w") as out:
        w = csv.writer(out)
        w.writerow("width gain optimism L T J".split())
        w.writerows(rows)
    (DIR / "selection.json").write_text(json.dumps(rows[0][:3]))
    print(rows[0], rows[-1])


def target():
    config = json.load(open(DIR / "selection.json"))
    suite = build_target()
    ca = cache(suite, False)
    static(suite, DIR)
    out = play(suite, ca, *config)
    save(DIR / "Online", (check(suite, path) for path in out))
    for m in ["SA-DW-DQN", "Prior", "MPC", *ABL]:
        custom(suite, m, DIR)
    assert np.array_equal(
        np.load(DIR / "SA-DW-DQN.npz")["act"],
        play(suite, ca, 14.0, 0.0, 0.0)[:, :, :, 1] / 10 - 1,
    )
    for m in ["Global", "Score", "Down", *ALIASES, *["Aug" + m for m in ALIASES]]:
        save(DIR / m, trained(suite, m))


if __name__ == "__main__":
    {"select": select, "target": target}[sys.argv[1]]()
