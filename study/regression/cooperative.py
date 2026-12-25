"""Out-of-fold local error weighting for static configuration records."""

import sys
import time

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.model_selection import KFold

from protocol import SEEDS, TARGETS, data, save


def features(x):
    r, b = x[:, :2].T
    n = x[:, 2] if x.shape[1] > 2 else np.zeros(len(x))
    fill = np.minimum((b - 1) / (2 * r), 1)
    # deviation from a nominal multiple of five, observed rates only
    jitter = r - 5 * np.rint(r / 5)
    f = np.c_[r, b, n, b / r, fill, r / b, b - 2 * r, jitter, abs(jitter), r * b]
    return r, b, n, fill, jitter, f


def experts(x, y, q, seed, j):
    r, b, n, fill, jitter, f = features(np.vstack((x, q)))
    cut = len(x)
    prior = fill if j == 0 else r
    residual = y - prior[:cut]

    def restore(z):
        v = z + prior[cut:]
        return np.maximum(0, v) if j == 0 else np.clip(v, 0, r[cut:])

    pred = {}
    for label, reg in [
        ("extra", ExtraTreesRegressor(n_estimators=96, random_state=seed, n_jobs=1)),
        ("forest", RandomForestRegressor(n_estimators=64, random_state=seed, n_jobs=1)),
        (
            "boost",
            GradientBoostingRegressor(
                n_estimators=120, max_depth=3, learning_rate=0.06, random_state=seed
            ),
        ),
        (
            "robust",
            GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.08,
                loss="absolute_error",
                random_state=seed,
            ),
        ),
    ]:
        reg.fit(f[:cut], residual)
        pred[label] = restore(reg.predict(f[cut:]))
    # Kernel ridge experts favor different degrees of local smoothing.
    for label, sr, sb, sg, sj, reg in [
        ("smooth", 35, 48, 0.4, 0, 0.04),
        ("local", 16, 20, 0.35, 0, 0.03),
        ("offset", 29, 55, 0.5, 1.4, 0.025),
        ("sharp", 12, 40, 0.6, 3, 0.03),
        ("capacity", 28, 8, 0.45, 0.5, 0.03),
    ]:
        z = np.c_[r / sr, b / sb, n / 1.2, fill / sg, np.clip(jitter, -1, 1) * sj]
        dist = cdist(z, z[:cut])
        gram = (1 + dist) * np.exp(-dist)
        gram[:cut].flat[:: cut + 1] += reg
        a = solve(gram[:cut], residual, assume_a="pos")
        pred[label] = restore(gram[cut:] @ a)
    # Distinguish small blocks, regions near the packing-time limit and grid edges.
    spacing = (
        10 if np.mean(np.abs(x[:, 0] - 10 * np.round(x[:, 0] / 10)) < 1) > 0.65 else 5
    )
    dev = r - spacing * np.round(r / spacing)
    delta = np.clip(dev / np.maximum(0.15, r / 200), -1.5, 1.5)
    u = np.c_[r / 28, np.log(b) / 0.42, n / 1.3, fill / 0.22, b / 75, delta * 0.55]
    for lab, coords, lam in [
        ("scale", u, 0.035),
        ("paired", np.c_[r / 14, b / 3, n / 0.8], 0.005),
        ("logblock", u[:, :5], 0.008),
        (
            "saturated",
            np.c_[r / 16, np.log(b) / 0.3, n / 1.3, fill / 0.25, b / 50, delta * 1.6],
            0.025,
        ),
    ]:
        dist = cdist(coords, coords[:cut])
        gram = (1 + dist) * np.exp(-dist)
        gram[:cut].flat[:: cut + 1] += lam
        coeff = solve(gram[:cut], residual, assume_a="pos")
        pred[lab] = restore(gram[cut:] @ coeff)
    # Interpolate along observed rates at a fixed block size and node count.
    pred["slice"] = np.empty(len(q))
    for bb, nn in np.unique(np.c_[b, n], axis=0):
        mask = (b == bb) & (n == nn)
        idx = np.flatnonzero(mask[:cut])
        idx = idx[np.argsort(r[idx])]
        select = mask[cut:]
        if len(idx):
            pred["slice"][select] = (
                np.interp(r[cut:][select], r[idx], residual[idx]) + prior[cut:][select]
            )
        else:
            pred["slice"][select] = pred["smooth"][select]
    pred["slice"] = np.maximum(0, pred["slice"])
    if j == 1:
        pred["slice"] = np.minimum(r[cut:], pred["slice"])
    # Robust residual models trained on capacity- and rate-dependent errors.
    for label, dist in [
        ("flow", np.c_[r / 28, b / 45, n / 2, fill / 0.19, r / (b + 10) / 3]),
        ("log", np.c_[r / 22, np.log(b) / 0.45, n / 1.7, fill / 0.24]),
    ]:
        # Local kernel smoothing on log-transformed ratios limits saturation spikes.
        z = cdist(dist, dist[:cut])
        gram = (1 + z) * np.exp(-z)
        gram[:cut].flat[:: cut + 1] += 0.04
        res = np.log1p(y / (prior[:cut] + 0.05))
        coeff = solve(gram[:cut], res - np.log(2), assume_a="pos")
        value = (prior[cut:] + 0.05) * np.expm1(np.log(2) + gram[cut:] @ coeff)
        pred[label] = restore(value - prior[cut:])
    return np.column_stack(list(pred.values())), list(pred)


def gating(x):
    r, b, n, fill, jitter, _ = features(x)
    return np.c_[r / 28, b / 45, n / 1.4, fill / 0.35, np.clip(jitter, -1, 1) * 0.8]


def relative_scores(y, p):
    e = abs(y[:, None] - p)
    return np.stack((e.mean(0), np.sqrt(np.mean(e**2, 0)), (e / y[:, None]).mean(0)), 1)


def combine(x, y, cv, q, preds):
    e = abs(cv - y[:, None])
    scale = np.maximum(np.median(e, axis=1), np.mean(e) * 0.1)
    risk = np.log1p(e / scale[:, None])
    distances = cdist(gating(q), gating(x))
    # Static risk estimates use held-out training errors only.
    out = {"equal": preds.mean(1)}
    for k in [16, 64, len(x)]:
        k = min(k, len(x))
        kernel = (
            np.ones_like(distances)
            if k == len(x)
            else np.exp(
                -distances
                / np.maximum(np.partition(distances, k - 1)[:, k - 1 :], 1e-7)[:, :1]
                * 2
            )
        )
        kernel /= kernel.sum(1, keepdims=True)
        local = kernel @ risk
        for temp in [0.03, 0.1, 0.3]:
            weights = softmax(-local / temp, axis=1)
            out[f"local_{k}_{temp}"] = (weights * preds).sum(1)
    # Positive stacking weights based on out-of-fold errors, independent of test labels.
    den = relative_scores(y, cv.mean(1, keepdims=True))[0]
    for loss in ["balanced", "squared", "relative"]:

        def objective(w, loss=loss):
            mae, rmse, mape = relative_scores(y, (cv @ w)[:, None])[0]
            score = np.array([mae, rmse, mape]) / den
            return (
                score.mean()
                if loss == "balanced"
                else score[1 if loss == "squared" else 2]
            ) + 0.025 * np.dot(w, w)

        m = preds.shape[1]
        w = minimize(
            objective,
            np.ones(m) / m,
            method="SLSQP",
            bounds=[(0, 1)] * m,
            constraints={"type": "eq", "fun": lambda a: a.sum() - 1},
            options={"maxiter": 150},
        ).x
        out[loss] = preds @ w
        adapt = softmax(
            np.log(np.maximum(w, 1e-8))[None, :] - neighborhood(distances, risk) / 0.12,
            axis=1,
        )
        out[loss + "_local"] = (adapt * preds).sum(1)
    # Adapt the degree of pooling to the local spread of held-out residuals.
    r, b, n, fill, _, _ = features(np.vstack([x, q]))
    narrow = np.c_[r / 18, np.log(b) / 0.38, n / 1.4, b / 50, fill / 0.25]
    prox = cdist(narrow[len(x) :], narrow[: len(x)])
    for decay in (1.0, 3.0):
        weights = softmax(-decay * prox, axis=1)
        for power in (1.0, 2.0):
            cost = (weights @ (e**power)) ** (1 / power)
            for exponent in (2, 6):
                coef = softmax(-exponent * np.log(cost + 1e-7), axis=1)
                out[f"error_{decay}_{power}_{exponent}"] = (coef * preds).sum(1)
    return out


def neighborhood(dist, risk):
    return softmax(-dist * 2, axis=1) @ risk


def run(ds, j):
    x, y, _rows, tr, va, te = data(ds)
    key = TARGETS[j]
    X, Y = x[tr], y[tr, j]
    Q = x[np.r_[va, te]]
    bank = []
    scores = []
    times = []
    for seed in SEEDS:
        start = time.monotonic()
        p, names = experts(X, Y, Q, seed, j)
        cv = np.zeros((len(tr), len(names)))
        for a, b in KFold(4, shuffle=True, random_state=seed).split(X):
            cv[b] = experts(X[a], Y[a], X[b], seed, j)[0]
        variants = {}
        for size in (9, 14, 16):
            for variant, values in combine(X, Y, cv[:, :size], Q, p[:, :size]).items():
                variants[f"{size}_{variant}"] = values
        # A less variable fallback in regions of model disagreement.
        median = np.median(p, 1)
        for name in list(variants):
            if name.endswith(("_local", "1.0_6")):
                variants["blend_" + name] = 0.55 * variants[name] + 0.45 * median
        names = list(variants)
        vv = np.column_stack(list(variants.values()))
        scores.append(relative_scores(y[va, j], vv[: len(va)]))
        bank.append(vv)
        times.append(time.monotonic() - start)
    avg = np.mean(scores, axis=0)
    cost = avg / avg.min(0)
    pick = np.argmin(cost.mean(1))
    print(ds, key, names[pick], avg[pick], flush=True)
    for seed, vv, s, elapsed in zip(SEEDS, bank, scores, times):
        meta = {
            "config": names[pick],
            "valid_scores": dict(zip(names, s.tolist())),
            "seconds": elapsed,
        }
        save(
            ds, "Cooperative", key, seed, vv[: len(va), pick], vv[len(va) :, pick], meta
        )
        size = names[pick].removeprefix("blend_").split("_")[0]
        equal = names.index(size + "_equal")
        save(
            ds,
            "Equal",
            key,
            seed,
            vv[: len(va), equal],
            vv[len(va) :, equal],
            {"size": size},
        )


if __name__ == "__main__":
    for j in range(2):
        run(sys.argv[1], j)
