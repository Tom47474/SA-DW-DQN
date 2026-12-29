"""Validation-only sensitivity of the frozen architecture and optional decision rules."""

import csv
from types import SimpleNamespace

import numpy as np
import torch

from train_matched import HERE
import policy
import select_policy
from design import training, sa
from evaluate_control import metrics
from policy import values, walk, score_pair, history

ETAS = (0, 2, 4, 8, 12, 16, 20)
OPTIONS = (
    "scene",
    "confidence",
    "pressure",
    "soft",
    "combined",
    "current",
    "forecast",
    "trend",
)


def save(name, head, rows):
    with (HERE / (name + ".csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split(","))
        w.writerows(rows)


def blind(s):
    return SimpleNamespace(rate=s[0].rate, pred=s[0].pred), s[1], s[2]


def checkpoint(name, seed):
    net = sa.Residual()
    net.load_state_dict(
        torch.load(
            HERE / "trained" / f"{name}_{seed}.pt",
            weights_only=True,
            map_location="cpu",
        )
    )
    return net.eval()


def matched(s, key):
    if key == "NoPrior4" or key in (16, 20):
        orig = policy.refit
        label = key if isinstance(key, str) else f"eta{key}"
        if key != "NoPrior4":
            policy.ETA[key] = label
        policy.refit = lambda m, seed: checkpoint(label, seed)
        try:
            q, net, inv, h = values(
                s, 4 if key == "NoPrior4" else key, 1, depth=4, aligned=True
            )
        finally:
            policy.refit = orig
        return (0 * q if key == "NoPrior4" else q), net, inv, h
    return values(s, key, 1, depth=4, aligned=True)


def projected(s, mode):
    """Interventions at inference only. History includes 24 pre-decision observations."""
    ix, n, inv, h = history(s)
    e = s[0]
    rate = e.rate[ix]
    diff = e.pred[ix] - rate
    change = np.abs(rate - e.rate[ix - 1])
    recent = h[:, 6:12].astype("f")
    std = recent.std(1)
    spread = np.tanh(std / 25)
    gate = np.exp(-((np.ptp(recent, 1) / 48) ** 2) - (change / 25) ** 2)
    slope = sa.state(e, ix, n)[:, 10] * 10
    trend = gate * (recent.mean(1) + 3.5 * slope - rate).clip(-10, 10)
    shift = (
        0.15
        * (1 - np.exp(-5 * sa.state(e, ix, n)[:, 4].clip(0, 4)))
        * np.exp(-change / 28)
    )
    level = rate + shift * diff + trend
    ensemble = mode == "combined"
    if mode == "confidence" or ensemble:
        # CFAD's first valid prediction is at local index 23. Wait for 6 outcomes.
        j = ix[:, None] - np.arange(6, 0, -1)
        a = abs(e.pred[j] - e.rate[j + 1]).mean(1)
        b = abs(e.rate[j] - e.rate[j + 1]).mean(1)
        trust = np.where(np.arange(len(ix)) % s[2] >= 6, (b + 1) / (a + b + 2), 0.5)
        level = rate + trend + 2 * trust * shift * diff
    if mode in ("current", "forecast", "trend"):
        level = {"current": rate, "forecast": e.pred[ix], "trend": rate + trend}[mode]
        if mode != "trend":
            gate = gate * 0
    x = sa.state(e, ix, n)
    w = 0.5 - 0.04 * np.tanh((80 * x[:, 3] - 30) / 32 + 0.24 * x[:, 6])
    radius = 0.85 * np.clip(
        (
            recent
            - (
                recent.mean(1)[:, None]
                + slope[:, None] * (np.arange(6, dtype="f") - 2.5)
            )
        ).std(1)
        * 1.45,
        1,
        9,
    )
    orig = sa.calibration
    try:
        sa.calibration = lambda: policy.table(1, "coop")
        if mode == "pressure" or ensemble:
            y = sa.model(level, n, radius)
            gap = (level / 200 - y[:, :, 1].max(1)).clip(0, 1)
            w = 0.5 - 0.04 * np.tanh((level - 120) / 40 + 5 * gap + 0.24 * x[:, 6])
        for t in range(3, -1, -1):
            y = sa.model(level + gate * (slope * t).clip(-20, 20), n, radius)
            u = (1 - w[:, None]) * y[:, :, 1] - w[:, None] * y[:, :, 0]
            if t == 3:
                q = sa.plan(u, 0.93, 15)
            else:
                q = u + 0.93 * q[:, sa.NB].max(2)
                q -= q.mean(1, keepdims=True)
    finally:
        sa.calibration = orig
    return q * 0.2, spread


def candidate(s, base, mode):
    q, net, inv, h = base
    adjust, spread = projected(s, mode)
    if mode in ("scene", "soft"):
        np.testing.assert_allclose(q, adjust, atol=2e-5)
        adjust = q
    if mode in ("scene", "combined"):
        net = net * (0.5 + spread[None, :, None])
    pair = adjust, net, inv, h
    if mode in ("soft", "combined"):
        p = ((60 - h[:, -1]) / 30).clip(0, 1) * (
            (130 - np.median(h[:, 9:12], axis=1)) / 40
        ).clip(0, 1)
        scores = adjust[None] + 0.25 * net - 0.02 * p[None, :, None] * np.arange(20)
        return walk(s, scores, inv)
    return walk(s, *score_pair(pair, 0.25, 60))


def validate():
    _, v = training(17)
    v.append(select_policy.stress())
    rows = {}
    for s in v:
        a = blind(s)
        for eta in ETAS:
            pair = matched(a, eta)
            actions = walk(a, *score_pair(pair, 0.25, 60))
            rows.setdefault(f"eta{eta:02}", []).append(
                np.mean([metrics(s, b.astype(int))[:, 2].mean() for b in actions])
            )
            if eta == 4:
                for mode in OPTIONS:
                    b = candidate(a, pair, mode)
                    rows.setdefault(mode, []).append(
                        np.mean([metrics(s, bb.astype(int))[:, 2].mean() for bb in b])
                    )
    reference = np.array(rows["eta04"])
    np.testing.assert_allclose(
        reference, [0.135617924, 0.125322381, -0.052320801], atol=2e-7
    )
    out = [
        [k, *v, np.mean(v), int(np.all(np.array(v) >= reference))]
        for k, v in rows.items()
    ]
    save("validation", "setting,Reserve,synthetic,sparse,mean,noninferior_all", out)
    print(*sorted(out, key=lambda a: -a[4]), sep="\n")


if __name__ == "__main__":
    validate()
