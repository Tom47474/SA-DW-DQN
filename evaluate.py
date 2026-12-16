"""Evaluate once-frozen policies and save all actions and trajectory means."""

import train as tr
from bounds import solve
from pathlib import Path
import sys
import numpy as np
import torch as t
from simulator import SEEDS
from sa_dw_dqn import ABL, config, chosen, prepare_policy, prepare, roll, Residual
from bench import make_env

OUT = Path("results")
OUT.mkdir(exist_ok=True)
TESTS = ["fresh", "fresh48", "fresh9", "test", "legacy6", "burst", "unseen", "pulse"]
ALIASES = ["AC", "PPO", "DDQN", "RPPO"]


def get(key):
    return (
        make_env("fresh", short=key == "fresh48", nine=key == "fresh9")
        if key.startswith("fresh")
        else make_env(key)
    )


def check(suite, path):
    env, (s, n, b), h = suite
    assert path.shape == (len(s), h, 4)
    act = (path[:, :, 1] / 10 - 1).astype(int)
    assert np.max(np.abs(np.diff(act, prepend=b[:, None], axis=1))) <= 1
    assert act.min() >= 0 and act.max() < 20
    y = env.y[s[:, None] + np.arange(h), n[:, None], act]
    assert np.array_equal(path[:, :, 2:], y)
    return y.mean(1, dtype=float), act.astype("u1")


def save(file, pairs):
    lt, act = zip(*pairs)
    np.savez_compressed(file, lt=np.array(lt), act=np.array(act))
    l, r = np.mean(lt, (0, 1))
    print(file, round((r / 200 - l) / 2, 6), flush=True)


def trained(suite, m):
    env, cases, h = suite
    aug = m.startswith("Aug")
    key = m.removeprefix("Aug")
    pre = "augmodels" if aug else "models"
    for seed in SEEDS if key in ALIASES else [0]:
        net = None
        if seed:
            net = tr.Policy(key) if key in ("PPO", "RPPO") else tr.Value(key)
            net.load_state_dict(t.load(f"{pre}/{key}_{seed}.pt", weights_only=True))
            net.eval()
        yield check(suite, tr.rollout(env, key, net, cases, h))


@t.no_grad()
def custom(suite, m, out):
    model = chosen if m in ["SA-DW-DQN", "Prior", "MPC"] else m
    ca = (
        prepare(suite, tuple(config["mpc"]))
        if m == "MPC"
        else prepare_policy(suite, model)
    )

    def runs():
        if m in ("MPC", "Prior"):
            yield check(suite, roll(suite, ca, ca[1]))
        else:
            for seed in SEEDS:
                net = Residual()
                net.load_state_dict(t.load(f"fit/{model}_{seed}.pt", weights_only=True))
                net.eval()
                q = ca[1] + config["alpha"] * net(ca[0]).numpy()
                yield check(suite, roll(suite, ca, q))

    save(out / m, runs())


def static(suite, out):
    e, (s, n, b), h = suite
    assert (b.reshape(-1, 4) == [4, 9, 14, 19]).all()
    y = e.y[s[::4, None] + np.arange(h), n[::4, None]].astype(float)
    opt = solve(y).reshape(-1, 3, 2)
    np.savez_compressed(out / "Oracle", lt=opt)
    for j in range(20):
        a = y[:, :, j, :].mean(1).repeat(4, axis=0)
        np.savez_compressed(out / ("F%d" % (10 * (j + 1))), lt=a[None, :])
    np.savez_compressed(
        out / "Cases",
        cases=np.stack((s, n, b)),
        H=h,
        load=e.rate[s[:, None] + np.arange(h)],
        forecast=e.pred[s[:, None] + np.arange(h) - 1],
    )


def main(names):
    valid = {
        "static",
        "MPC",
        chosen,
        "Prior",
        *ABL,
        "Global",
        "Score",
        "Down",
        *ALIASES,
        *["Aug" + m for m in ALIASES],
    }
    if not set(names) <= valid:
        raise ValueError(f"Unknown methods: {set(names) - valid}")
    for key in TESTS:
        suite = get(key)
        out = OUT / key
        out.mkdir(exist_ok=True)
        for m in names:
            if m == "static":
                static(suite, out)
            elif m in ("MPC", "SA-DW-DQN", "Prior", *ABL):
                custom(suite, m, out)
            else:
                save(out / m, trained(suite, m))


if __name__ == "__main__":
    main(
        sys.argv[1:]
        or [
            "static",
            "MPC",
            "SA-DW-DQN",
            "Prior",
            *ABL,
            "Global",
            "Score",
            "Down",
            *ALIASES,
            *["Aug" + m for m in ALIASES],
        ]
    )
