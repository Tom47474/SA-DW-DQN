"""Scene-aware dynamic-weight Double Q using post-decision states.
The all-action training signal is derived ONLY from the calibration records
for orderers 3, 5 and 7 and past training loads. No test labels are used.
"""

import copy, time, json
from pathlib import Path
from train import update, T
from simulator import F, SEEDS
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as f
from bench import make_env
from augmented import trainenv, batch
from functools import lru_cache

NB = np.clip(np.arange(20)[:, None] + [-1, 0, 1], 0, 19)
NT = T(NB)


@lru_cache(maxsize=1)
def calibration():
    # Original training triplets only. Local interpolation on a one-TPS grid,
    # with duplicate arrival rates averaged.
    src = np.loadtxt("data/HFBTP.csv", skiprows=1, delimiter=",")
    src = src[src[:, 2] != 9]
    assert len(src) == 18564
    cal = np.zeros((201, 4, 20, 2), F)
    for i, n in enumerate([3, 5, 7]):
        for j in range(20):
            a = src[(src[:, 2] == n) & (src[:, 1] == 10 * (j + 1))]
            xx, k = np.unique(a[:, 0], return_inverse=True)
            for c, idx in enumerate([4, 3]):
                yy = np.bincount(k, weights=a[:, idx]) / np.bincount(k)
                cal[:, i, j, c] = np.interp(np.arange(201), xx, yy)
    cal[:, 3] = cal[:, :3].mean(1)
    cal[:, :, :, 1] /= 200
    return cal


def model(level, n, sig=0.0):
    rate = np.clip(level, 10, 200)

    def at(r):
        r = r.clip(10, 200)
        a = r.astype(int)
        b = np.minimum(200, a + 1)
        return cal[a, n] + (cal[b, n] - cal[a, n]) * (r - a).astype(F)[:, None, None]

    cal = calibration()
    q = at(rate)
    if np.any(sig):
        q = 0.5 * q + 0.25 * (at(rate + sig) + at(rate - sig))
    return q


def state(e, idx, n):
    # Environment's predictor uses the past 24 observations. For exogenous
    # scene descriptors the same history is available, independent of b.
    r = e.rate[idx]
    pred = e.pred[idx]
    h = e.rate[idx[:, None] - np.arange(11, -1, -1)]
    fs = [(r - 100) / 80, (pred - r) / 20, (n - 1) / 2]
    for w in (3, 6, 12):
        a = h[:, -w:]
        d = np.arange(w, dtype=F) - (w - 1) / 2
        fs.extend(
            [
                (a.mean(1) - 100) / 80,
                a.std(1) / 25,
                (r - a[:, 0]) / 60,
                (a * d).sum(1) / (d @ d) / 10,
            ]
        )
    return np.stack(fs, 1).clip(-4, 4).astype(F)


def smooth(r, e, idx, n, blend, noise, adaptive):
    cf = e.pred[idx]
    x = state(e, idx, n)
    # Anchor to recent level after abrupt change. Variability lowers persistence.
    jump = np.abs(r - e.rate[idx - 1])
    shift = blend * (1 - np.exp(-5 * x[:, 4].clip(0, 4))) * np.exp(-jump / 28)
    level = r + shift * (cf - r)
    scale = noise * np.clip(x[:, 8] * 25, 0.8, 8)  # 6-window deviation
    y = model(level, n, scale)
    # Temporary throughput priority when the fast scene is rising or intense.
    wt = (0.5 - adaptive * np.tanh((x[:, 3] * 80 - 30) / 32 + 0.24 * x[:, 6])).astype(F)
    u = (1 - wt[:, None]) * y[:, :, 1] - wt[:, None] * y[:, :, 0]
    return x, u, wt, y


def plan(u, gamma, H):
    v = u.copy()
    for _ in range(1, H):
        z = np.maximum(np.maximum(v[:, np.r_[0, 0:19]], v), v[:, np.r_[1:20, 19]])
        v = u + gamma * (z - z.mean(1, keepdims=True))
    return v - v.mean(1, keepdims=True)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(
            nn.Linear(15, 32), nn.SiLU(), nn.Linear(32, 16), nn.Tanh()
        )
        self.net = nn.Sequential(
            nn.Linear(16 + 40, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 20),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        z = self.net(t.cat([self.scene(x[:, :15]), x[:, 15:]], 1))
        return z - z.mean(1, keepdim=True)


# blend with CFAD, load uncertainty scale, dynamic reward coefficient, discount, prior depth
CFG = {
    "A": (0.0, 0.0, 0.0, 0.83, 6),
    "B": (0.6, 1.0, 0.10, 0.83, 6),
    "C": (0.6, 1.0, 0.18, 0.62, 5),
    "D": (0.6, 1.0, 0.0, 0.83, 6),
    "E": (1.0, 1.5, 0.08, 0.92, 10),
    "G": (0.25, 0.6, 0.08, 0.83, 6),
}


def features(e, idx, n, cfg):
    blend, noise, adapt, gamma, h = cfg
    scene, u, w, y = smooth(e.rate[idx], e, idx, n, blend, noise, adapt)
    prior = plan(u, gamma, h)
    return np.c_[scene, y.reshape(-1, 40)].astype(F), prior.astype(F), w


def shapeq(q):
    return q - q.mean(1, keepdim=True)


def data(e, seed, cfg):
    g = np.random.default_rng(seed + 987)
    triples = []
    for j in range(40):
        ts, n, _ = batch(e, g)
        ix = ts[:, None] + np.arange(48)
        triples.append(
            np.c_[ix.ravel(), n.repeat(48), np.tile(np.arange(48) != 47, 24)]
        )
    ix, n, cont = np.vstack(triples).T
    x, q, w = features(e, ix - 1, n, cfg)
    nx, nq, _ = features(e, ix, n, cfg)
    actual = e.y[ix, n]
    r = (1 - w[:, None]) * actual[:, :, 1] / 200 - w[:, None] * actual[:, :, 0]
    return tuple(T(a) for a in (x, q, nx, nq, r, cont.astype(F)))


def prepare(suite, cfg):
    e, (start, n, b), length = suite
    # predictions are computed in batches, using only causal prefixes
    a = np.unique(np.c_[start, n], axis=0)
    ts = (a[:, 0, None] + np.arange(length) - 1).ravel()
    ns = a[:, 1].repeat(length)
    x, v, w = features(e, ts, ns, cfg)
    invert = np.unique(np.c_[start, n], axis=0, return_inverse=True)[1]
    return T(x), v, invert


def roll(suite, cache, q):
    env, (start, n, b), H = suite
    z = q.reshape(-1, H, 20)
    a = cache[2]
    b = b.copy()
    i = np.arange(len(b))
    out = np.empty((len(b), H, 4), F)
    for k in range(H):
        v = z[a, k]
        targets = NB[b]
        b = targets[i, v[i[:, None], targets].argmax(1)]
        out[:, k, 0] = env.rate[start + k]
        out[:, k, 1] = 10 * (b + 1)
        out[:, k, 2:] = env.y[start + k, n, b]
    return out


def measure(arr):
    l, tp = arr[:, :, 2:].astype(float).mean((0, 1))
    return np.array([l, tp, 0.5 * (tp / 200 - l)])


@t.no_grad()
def val(suites, caches, net, alpha=1.0):
    res = []
    for s, ca in zip(suites, caches):
        x, v, inv = ca
        q = v + alpha * net(x).numpy()
        res.extend(measure(roll(s, ca, q)))
    return [*res, 0.5 * (res[2] + res[5])]


def fit(e, suites, caches, m, seed):
    cfg = CFG[m]
    tic = time.time()
    t.manual_seed(seed)
    g = np.random.default_rng(seed)
    x, q, nx, nq, r, cont = data(e, seed, cfg)
    net = Residual()
    target = copy.deepcopy(net)
    opt = t.optim.AdamW(net.parameters(), lr=0.001)
    logs = []
    best = -1e6
    gamma = cfg[3]
    # Each TD target is a vector of post-decision values for all current actions.
    # Q and expected future V are centered by rows (policy-invariant constant).
    for step in range(1, 1921):
        j = T(g.integers(len(x), size=128))
        with t.no_grad():
            sel = (nq[j] + net(nx[j]))[:, NT].argmax(2)
            nextv = (nq[j] + target(nx[j]))[:, NT].gather(2, sel[:, :, None]).squeeze(2)
            y = shapeq(r[j] + gamma * cont[j, None] * nextv)
        estimate = q[j] + net(x[j])
        loss = f.smooth_l1_loss(estimate, y, beta=0.08)
        update(opt, loss, net)
        if step % 80 == 0:
            target.load_state_dict(net.state_dict())
        if step % 192 == 0:
            scores = val(suites, caches, net)
            logs.append([step, *scores])
            if scores[-1] > best:
                best = scores[-1]
                state = copy.deepcopy(net.state_dict())
                pick = step
    t.save(state, f"fit/{m}_{seed}.pt")
    net.load_state_dict(state)
    # Compare residual shrinkage on validation, without changing the checkpoint.
    scan = {
        str(alpha): val(suites, caches, net, alpha)
        for alpha in [0, 0.25, 0.5, 0.75, 1.0]
    }
    Path(f"fit/{m}_{seed}.json").write_text(
        json.dumps(dict(step=pick, checks=logs, scan=scan))
    )
    print(
        m,
        seed,
        pick,
        np.round(list(np.array(list(scan.values()))[:, -1]), 6),
        round(time.time() - tic, 1),
        flush=True,
    )


# (forecast gain, relative spread, weight response, discount, prior depth), target rollout, first-difference loss, prior scaling
TRIALS = {
    "H": ((0.20, 0.50, 0.05, 0.95, 18), 1, 3.0, 1.0),
    "I": ((0.30, 0.85, 0.08, 0.93, 16), 4, 5.0, 1.0),
    "J": ((0.20, 0.75, 0.0, 0.90, 15), 4, 5.0, 1.0),
    "K": ((0.20, 0.55, 0.05, 0.90, 16), 1, 5.0, 0.0),
    "L": ((0.20, 0.55, 0.05, 0.90, 16), 4, 5.0, 0.0),
    "M": ((0.20, 0.55, 0.05, 0.90, 16), 4, 5.0, 0.35),
    "N": ((0.15, 0.9, 0.11, 0.88, 12), 6, 10.0, 0.5),
    "O": ((0.35, 0.65, 0.13, 0.85, 12), 3, 5.0, 0.6),
}
extra = {
    "P": ((0.12, 0.75, 0.06, 0.94, 18), 6, 10.0, 0.35),
    "Q": ((0.22, 1.1, 0.08, 0.94, 18), 4, 5.0, 0.4),
    "R": ((0.45, 1.0, 0.03, 0.9, 16), 4, 5.0, 0.35),
    "S": ((0.12, 1.2, 0.06, 0.86, 16), 3, 12.0, 0.27),
    "T": ((0.15, 1.0, 0.05, 0.96, 20), 2, 8.0, 0.2),
    "U": ((0.30, 1.15, 0.03, 0.95, 20), 5, 10.0, 0.25),
}
TRIALS.update(extra)
TRIALS.update(
    {
        "V1": ((0.12, 1.2, 0.06, 0.86, 16), 3, 12.0, 0.27),
        "V2": ((0.12, 1.2, 0.06, 0.92, 16), 3, 18.0, 0.08),
        "V3": ((0.20, 1.0, 0.03, 0.94, 18), 5, 18.0, 0.05),
        "V4": ((0.20, 0.6, 0.03, 0.94, 18), 1, 18.0, 0.06),
        "V5": ((0.15, 0.85, 0.04, 0.90, 16), 3, 10.0, 0.15),
        "V6": ((0.12, 1.1, 0.06, 0.86, 16), 3, 12.0, 0.27),
    }
)


def difference_loss(estimate, y, m, ad):
    err = estimate - y
    diff = t.diff(err)
    gap = err[:, 2:] - err[:, :-2]
    if m in ("V1", "V6"):
        return f.smooth_l1_loss(estimate, y, beta=0.16) + ad * (
            f.smooth_l1_loss(diff, t.zeros_like(diff), beta=0.12)
            + 0.5 * f.smooth_l1_loss(gap, t.zeros_like(gap), beta=0.12)
        )
    return err.square().mean() + ad * (diff.square().mean() + 0.5 * gap.square().mean())


TRIALS.update(
    {
        "Z1": ((0.15, 0.70, 0.04, 0.93, 18), 3, 12.0, 0.32),
        "Z2": ((0.15, 0.70, 0.04, 0.93, 18), 3, 12.0, 0.32),
        "Z3": ((0.15, 0.85, 0.04, 0.93, 18), 4, 12.0, 0.20),
        "SA-DW-DQN": ((0.15, 0.85, 0.04, 0.93, 18), 4, 12.0, 0.20),
        "Z5": ((0.15, 1.0, 0.04, 0.90, 16), 3, 18.0, 0.10),
        "Z6": ((0.15, 1.0, 0.04, 0.90, 16), 3, 18.0, 0.10),
    }
)

# Keep the 32 model-selection candidates separate from subsequent ablations.
CANDIDATES = [*CFG, *TRIALS]
config = json.loads(Path("config.json").read_text())
chosen = config["model"]
if json.loads(json.dumps(TRIALS[chosen])) != config["settings"]:
    raise ValueError("Check config.json against the training grid")
cfg, k, ad, scale = TRIALS[chosen]
ABL = [
    "NoScene",
    "EqualWeight",
    "OneStep",
    "NoDiff",
    "NoPrior",
    "NoForecast",
    "NoTrend",
]
for m in ABL:
    conf = list(cfg)
    if m == "EqualWeight":
        conf[2] = 0.0
    if m == "NoForecast":
        conf[0] = 0.0
    TRIALS[m] = (
        tuple(conf),
        1 if m == "OneStep" else k,
        0.0 if m == "NoDiff" else ad,
        0.0 if m == "NoPrior" else scale,
    )


def basic_state(e, ix, n, trial):
    cfg, k, ad, scale = TRIALS[trial]
    x, q, _ = features(e, ix, n, cfg)
    return x, q * scale


def trend(e, ix, n, trial):
    if trial not in [chosen, *ABL] and not trial.startswith("Z"):
        return basic_state(e, ix, n, trial)
    cfg, k, ad, scale = TRIALS[trial]
    blend, noise, adapt, gamma, h = cfg
    x = state(e, ix, n)
    r = e.rate[ix]
    recent = e.rate[ix[:, None] - np.arange(5, -1, -1)]
    slope = 10 * x[:, 10]
    mu = recent.mean(1)
    err = recent - (mu[:, None] + slope[:, None] * (np.arange(6, dtype=F) - 2.5))
    jump = np.abs(r - e.rate[ix - 1])
    std = err.std(1)
    mode = trial in {"Z1", "Z3", "Z5"}
    # extrapolate trend, suppress extrapolation at change points
    gate = np.exp(-np.square(np.ptp(recent, 1) / 48) - np.square(jump / 25))
    trend_level = mu + 3.5 * slope
    shift = blend * (1 - np.exp(-5 * x[:, 4].clip(0, 4))) * np.exp(-jump / 28)
    level = (
        r
        + shift * (e.pred[ix] - r)
        + (0.70 if mode else 1.0) * gate * (trend_level - r).clip(-10, 10)
    )
    y = model(level, n, noise * np.clip(std * 1.45, 1, 9))
    wt = 0.5 - adapt * np.tanh((x[:, 3] * 80 - 30) / 32 + 0.24 * x[:, 6])
    u = (1 - wt[:, None]) * y[:, :, 1] - wt[:, None] * y[:, :, 0]
    return np.c_[x, y.reshape(-1, 40)].astype(F), plan(u, gamma, h).astype(F) * scale


def policy_state(e, ix, n, trial):
    if trial == "NoTrend":
        return basic_state(e, ix, n, trial)
    x, q = trend(e, ix, n, trial)
    if trial == "NoScene":
        x[:, :15] = 0.0
    if trial == "NoForecast":
        x[:, 1] = 0.0
    return x, q


def prepare_policy(suite, m):
    e, (start, n, b), length = suite
    a, inv = np.unique(np.c_[start, n], axis=0, return_inverse=True)
    ts = (a[:, 0, None] + np.arange(length) - 1).ravel()
    ns = a[:, 1].repeat(length)
    x, q = policy_state(e, ts, ns, m)
    return T(x), q, inv


def samples(e, seed, m):
    cfg, k, ad, scale = TRIALS[m]
    g = np.random.default_rng(seed + 987)
    triples = []
    for j in range(40):
        ts, n, _ = batch(e, g)
        ix = ts[:, None] + np.arange(48)
        triples.append(
            np.c_[ix.ravel(), n.repeat(48), np.tile(np.arange(48, 0, -1), 24)]
        )
    ix, n, left = np.vstack(triples).T
    x, q = policy_state(e, ix - 1, n, m)
    nx, nq = policy_state(e, ix + np.minimum(left, k) - 1, n, m)
    # Multi-step DP interior, bootstrapped tail only if nonterminal.
    wt = 0.5 - cfg[2] * np.tanh((x[:, 3] * 80 - 30) / 32 + 0.24 * x[:, 6])
    if m == "NoScene":
        f = state(e, ix - 1, n)
        wt = 0.5 - cfg[2] * np.tanh((f[:, 3] * 80 - 30) / 32 + 0.24 * f[:, 6])
    yt = e.y[ix, n]
    r = (1 - wt[:, None]) * yt[:, :, 1] / 200 - wt[:, None] * yt[:, :, 0]
    return tuple(T(a) for a in (x, q, nx, nq, r, left))


def maxadj(z):
    return t.maximum(
        z, t.maximum(t.cat([z[:, 0:1], z[:, :-1]], 1), t.cat([z[:, 1:], z[:, -1:]], 1))
    )


def training_loss(estimate, y, m, ad):
    """Ablate one objective at a time. Use MSE and both differences for SA-DW-DQN."""
    if m in {"Z1", "Z2"}:
        return difference_loss(estimate, y, "V1", ad)
    if m in [chosen, *ABL] or m[0] == "Z":
        return difference_loss(estimate, y, "V2", ad)
    if m[0] == "V":
        return difference_loss(estimate, y, m, ad)
    return f.smooth_l1_loss(estimate, y, beta=0.16) + ad * f.smooth_l1_loss(
        t.diff(estimate), t.diff(y), beta=0.07
    )


def fit_multistep(e, suites, caches, m, seed):
    cfg, k, ad, scale = TRIALS[m]
    tic = time.time()
    t.manual_seed(seed)
    g = np.random.default_rng(seed)
    x, q, nx, nq, r, left = samples(e, seed, m)
    net = Residual()
    target = copy.deepcopy(net)
    opt = t.optim.AdamW(net.parameters(), lr=0.0015)
    logs = []
    best = -1e6
    gamma = cfg[3]
    for step in range(1, 1921):
        j = T(g.integers(len(x), size=128))
        with t.no_grad():
            sel = (nq[j] + net(nx[j]))[:, NT].argmax(2)
            valnext = (
                (nq[j] + target(nx[j]))[:, NT].gather(2, sel[:, :, None]).squeeze(2)
            )
            u = valnext * (left[j, None] > k)
            for a in reversed(range(k)):
                y = shapeq(r[j + t.minimum(left[j] - 1, t.tensor(a))] + gamma * u)
                if a:
                    u = t.where((left[j, None] > a), maxadj(y), u)
        estimate = q[j] + net(x[j])
        loss = training_loss(estimate, y, m, ad)
        update(opt, loss, net)
        if step % 80 == 0:
            target.load_state_dict(net.state_dict())
        if step % 192 == 0:
            scores = val(suites, caches, net)
            logs.append([step, *scores])
            if scores[-1] > best:
                best = scores[-1]
                model = copy.deepcopy(net.state_dict())
                pick = step
    t.save(model, f"fit/{m}_{seed}.pt")
    net.load_state_dict(model)
    scan = {
        str(alpha): val(suites, caches, net, alpha)
        for alpha in [0, 0.25, 0.5, 0.75, 1.0]
    }
    Path(f"fit/{m}_{seed}.json").write_text(
        json.dumps(dict(step=pick, checks=logs, scan=scan))
    )
    print(
        m,
        seed,
        pick,
        np.round(list(np.array(list(scan.values()))[:, -1]), 6),
        round(time.time() - tic, 1),
        flush=True,
    )


def execute(keys, seeds=SEEDS):
    """Training and checkpoint selection use natural and generated validation data only."""
    Path("fit").mkdir(exist_ok=True)
    e = trainenv()
    suites = [make_env("valid"), make_env("valmix")]
    for m in keys:
        if m in CFG:
            caches = [prepare(s, CFG[m]) for s in suites]
            trainer = fit
        elif m in TRIALS:
            caches = [prepare_policy(s, m) for s in suites]
            trainer = fit_multistep
        else:
            raise ValueError(m)
        for seed in seeds:
            trainer(e, suites, caches, m, seed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", nargs="?", choices=["main", "ablate", "search"], default="main"
    )
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="single training seed for a smoke test"
    )
    args = parser.parse_args()
    execute(
        {"main": [chosen], "ablate": ABL, "search": CANDIDATES}[args.group],
        SEEDS if args.seed is None else [args.seed],
    )
