from simulator import D, F, Replay, surface
import numpy as np
from forecast import predict

TYPES = ["Step", "Cycle", "Pulse", "Switch"]
EVAL_SEED = 54021531
VAL_SEED = 219486
TRAIN_SEED = 742331


def workloads(seed, number, length=288):
    # Each path is generated independently. Input in TPS. First 24 windows for the predictor only.
    paths = []
    for kind in range(4):
        for k in range(number):
            rng = np.random.default_rng(np.random.SeedSequence([seed, kind, k]))
            L = length + 24
            low = rng.uniform(25, 85)
            high = rng.uniform(150, 200)
            noise = rng.uniform(1, 6)
            if kind == 0:
                y = []
                phase = rng.integers(2)
                while len(y) < L:
                    y.extend(
                        [rng.uniform(150, 200) if phase else rng.uniform(25, 85)]
                        * rng.integers(15, 55)
                    )
                    phase = 1 - phase
                x = np.array(y[:L])
            elif kind == 1:
                x = low + (high - low) * (
                    0.5
                    + 0.5
                    * np.sin(
                        2 * np.pi * np.arange(L) / rng.uniform(36, 102)
                        + rng.uniform(0, 2 * np.pi)
                    )
                )
            elif kind == 2:
                x = np.full(L, low)
                start = rng.integers(1, 22)
                while start < L:
                    end = start + rng.integers(4, 19)
                    x[start:end] = rng.uniform(150, 200)
                    start = end + rng.integers(9, 39)
            else:
                x = []
                level = rng.uniform(15, 200)
                for _ in range(L):
                    if rng.random() < 0.13:
                        level = rng.uniform(15, 200)
                    x.append(level)
                x = np.array(x)
            paths.append(np.clip(x + rng.normal(0, noise, L), 10, 200))
    return np.array(paths, F)


def make_env(kind, short=False, nine=False, oneclass=None):
    r = Replay()
    if kind in ["valid", "test", "unseen", "burst", "pulse"]:
        return r, r.cases(kind), 48
    if kind == "legacy6":
        return (
            r,
            np.array(
                np.meshgrid([24 * D], [0, 1, 2], [4, 9, 14, 19], indexing="ij")
            ).reshape(3, -1),
            6 * D,
        )
    assert kind in ["valmix", "fresh", "augment"]
    key = {
        "valmix": (VAL_SEED, 4, 96),
        "fresh": (EVAL_SEED, 24, 288),
        "augment": (TRAIN_SEED, 64, 96),
    }[kind]
    v = workloads(*key)
    if oneclass is not None:
        v = v[oneclass * key[1] : (oneclass + 1) * key[1]]
    r.rate = v.ravel()
    r.pred = predict(v).clip(10, 200).ravel()
    r.y = surface(r.rate)
    r.fcidx = np.rint((r.pred - 10) / 5).astype(int).clip(0, 38)
    starts = np.arange(len(v)) * v.shape[1] + 24
    if short:
        starts = (starts[:, None] + np.arange(0, key[2], 48)).ravel()
    return (
        r,
        np.array(
            np.meshgrid(
                starts, [3] if nine else [0, 1, 2], [4, 9, 14, 19], indexing="ij"
            )
        ).reshape(3, -1),
        48 if short else key[2],
    )
