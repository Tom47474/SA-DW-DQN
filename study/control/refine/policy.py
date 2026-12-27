"""Scene-aware planning and Double-Q inference using training measurements only."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from design import SEEDS, sa, setmodel, surface
from evaluate_control import load

HERE = Path(__file__).resolve().parent
RESULT = HERE / "results"
RESULT.mkdir(exist_ok=True)
METHOD = sa.chosen
ETA = {0: "EqualWeight", 2: "eta02", 4: METHOD, 8: "eta08", 12: "eta12"}
VARIANTS = ["NoScene", "NoForecast", "NoDiff", "AllDDQN", "AllMINTO", "AllZero"]


@lru_cache(None)
def refit(m, seed):
    net = sa.Residual()
    net.load_state_dict(
        torch.load(
            RESULT / "fit" / f"{m}_{seed}.pt", weights_only=True, map_location="cpu"
        )
    )
    return net.eval()


@lru_cache(None)
def table(mix, kind):
    # shrink cooperative response toward piecewise-linear values, calibration only.
    raw = surface()
    raw[..., 1] /= 200
    v = (1 - mix) * setmodel(kind) + mix * raw
    # median is insensitive to a single extreme congestion measurement.
    v[:, 3] = np.median(v[:, :3], axis=1)
    return v


def history(s):
    e, (start, n, _), H = s
    un, inv = np.unique(np.c_[start, n], axis=0, return_inverse=True)
    ix = (un[:, 0, None] + np.arange(H) - 1).ravel()
    nodes = un[:, 1].repeat(H)
    h = e.rate[ix[:, None] - np.arange(11, -1, -1)]
    start = (un[:, 0] - getattr(e, "prefix", 24)).repeat(H)
    lo = ix - 47
    cs = np.r_[0.0, np.cumsum(e.rate, dtype=float)]
    mean = np.where(lo >= start, (cs[ix + 1] - cs[lo.clip(min=0)]) / 48, np.inf)
    return ix, nodes, inv, np.c_[h, mean]


@torch.no_grad()
def values(s, eta, mix, variant="full", depth=1, seeds=tuple(SEEDS), aligned=False):
    ix, n, inv, h = history(s)
    orig = sa.calibration
    m = variant if variant in VARIANTS else ETA[eta]
    mode = variant if variant in sa.ABL else METHOD
    before = sa.TRIALS[mode]
    a = list(before[0])
    a[2] = eta / 100
    if variant in ("NoScene", "NoForecast", "NoDiff", "AllZero", "AllDDQN", "AllMINTO"):
        assert eta == 4, "use the archived matched training settings"
    try:
        v = table(mix, "equal" if variant == "EqualMix" else "coop")
        if variant == "NoTransfer":
            v = v.copy()
            v[:, 3] = v[:, :3].mean(1)
        neural = table(
            1 if variant == "Interp" else 0,
            "equal" if variant == "EqualMix" else "coop",
        )
        if variant == "Pilot":
            neural = v
        if variant == "NoTransfer":
            neural = neural.copy()
            neural[:, 3] = neural[:, :3].mean(1)
        sa.calibration = lambda: neural
        sa.TRIALS[mode] = (tuple(a), *before[1:])
        x, _ = sa.policy_state(s[0], ix, n, mode)
        sa.calibration = lambda: v
        q = project(s[0], ix, n, mode, depth)
    finally:
        sa.TRIALS[mode] = before
        sa.calibration = orig
    if variant == "AllZero":
        q *= 0
    transfer = (n == 3) & (variant != "NoTransfer")
    # No extrapolation of the node-coordinate input to the network.
    if variant != "NoScene":
        x[transfer, 2] = 0
    net = np.stack(
        [
            (refit if aligned else load)(m, seed)(torch.from_numpy(x)).numpy()
            for seed in seeds
        ]
    )
    net[:, transfer] *= 0.25
    return q, net, inv, h


def project(e, ix, n, mode, depth):
    # Linear trend extrapolation is damped after jumps. Tail holds last level.
    if depth == 1:
        return sa.policy_state(e, ix, n, mode)[1]
    (blend, noise, eta, gamma, H), _, _, scale = sa.TRIALS[mode]
    x = sa.state(e, ix, n)
    r = e.rate[ix]
    a = e.rate[ix[:, None] - np.arange(5, -1, -1)]
    slope = 10 * x[:, 10]
    mu = a.mean(1)
    residual = a - (mu[:, None] + slope[:, None] * (np.arange(6, dtype="f") - 2.5))
    jump = np.abs(r - e.rate[ix - 1])
    gate = np.exp(-((np.ptp(a, 1) / 48) ** 2) - (jump / 25) ** 2)
    level = (
        r
        + blend
        * (1 - np.exp(-5 * x[:, 4].clip(0, 4)))
        * np.exp(-jump / 28)
        * (e.pred[ix] - r)
        + gate * (mu + 3.5 * slope - r).clip(-10, 10)
    )
    radius = noise * np.clip(residual.std(1) * 1.45, 1, 9)
    w = 0.5 - eta * np.tanh((80 * x[:, 3] - 30) / 32 + 0.24 * x[:, 6])
    for t in range(depth - 1, -1, -1):
        y = sa.model(level + gate * (slope * t).clip(-20, 20), n, radius)
        u = (1 - w[:, None]) * y[:, :, 1] - w[:, None] * y[:, :, 0]
        if t == depth - 1:
            value = sa.plan(u, gamma, H - t)
        else:
            value = u + gamma * value[:, sa.NB].max(2)
            value -= value.mean(1, keepdims=True)
    return value * scale


def score_pair(pair, alpha, threshold, short=False):
    q, net, inv, h = pair
    scores = q[None] + alpha * net
    if threshold:
        # Suppress isolated spikes when both the 48-window background and
        # the short-term median are low. Reach the smallest size one step at a time.
        background = np.median(h[:, :12], axis=1) if short else h[:, -1]
        mask = (background < threshold) & (np.median(h[:, 9:12], axis=1) < 130)
        scores[:, mask] = -np.arange(20, dtype=np.float32)
    return scores, inv


def walk(s, scores, inv):
    H = s[2]
    k = len(scores)
    z = scores.reshape(k, -1, H, 20)
    b = np.broadcast_to(s[1][2], (k, len(inv)))
    rows = np.arange(k)[:, None]
    ans = np.empty((k, len(inv), H), np.uint8)
    for t in range(H):
        a = sa.NB[b]
        u = z[rows[:, :, None], inv[None, :, None], t, a]
        b = np.take_along_axis(a, u.argmax(2)[..., None], 2)[:, :, 0]
        ans[:, :, t] = b
    return ans


def actions(
    s,
    eta,
    mix,
    alpha,
    threshold,
    depth=1,
    variant="full",
    seeds=tuple(SEEDS),
    aligned=False,
):
    pair = values(s, eta, mix, variant, depth, seeds=seeds, aligned=aligned)
    return walk(s, *score_pair(pair, alpha, threshold))
