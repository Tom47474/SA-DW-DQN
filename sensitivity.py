"""Erase per-episode scene history at the start of each segment. CFAD history stays available to every policy."""

import copy
import numpy as np
import torch as t
from simulator import SEEDS
from train import T
from evaluate import save, check, get, OUT, TESTS
from sa_dw_dqn import prepare_policy, chosen, config, policy_state, Residual, roll


@t.no_grad()
def cold(key):
    suite = get(key)
    ca = prepare_policy(suite, chosen)
    e, (s, n, b), h = suite
    # For each early time truncate the 12-load buffer. CFAD has identical history as for other agents.
    a = np.unique(np.c_[s, n], axis=0)
    tmp = copy.copy(e)
    for pos in range(11):
        ix = a[:, 0] + pos - 1
        tmp.rate = e.rate.copy()
        tmp.rate[ix[:, None] - np.arange(pos + 1, 12)] = tmp.rate[ix[:, None] - pos]
        x, v = policy_state(tmp, ix, a[:, 1], chosen)
        ca[0][pos::h] = T(x)
        ca[1][pos::h] = v
    pairs = []
    for seed in SEEDS:
        net = Residual()
        net.load_state_dict(t.load(f"fit/{chosen}_{seed}.pt", weights_only=True))
        net.eval()
        q = ca[1] + config["alpha"] * net(ca[0]).numpy()
        pairs.append(check(suite, roll(suite, ca, q)))
    save(OUT / key / "Cold", pairs)


if __name__ == "__main__":
    for key in TESTS:
        cold(key)
