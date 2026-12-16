"""Finite-horizon, exogenous workload replay against an empirical Fabric response surface."""

import numpy as np

F = np.float32
H = 48
D = 288
SEEDS = [17, 29, 43, 61, 83, 97, 109, 127, 137, 151]
WINS = (3, 6, 12)


def surface(rates):
    tab = np.loadtxt("data/HFBTP.csv", delimiter=",", skiprows=1)
    res = np.zeros((len(rates), 4, 20, 2), F)
    for i, n in enumerate([3, 5, 7, 9]):
        for j, b in enumerate(range(10, 201, 10)):
            x = tab[(tab[:, 2] == n) & (tab[:, 1] == b)]
            assert len(x) == 39
            xx, ids = np.unique(x[:, 0], return_inverse=True)
            for k, idx in enumerate([4, 3]):
                yy = np.bincount(ids, weights=x[:, idx]) / np.bincount(ids)
                res[:, i, j, k] = np.interp(np.clip(rates, 10, 200), xx, yy)
    return res


def build():
    from forecast import predict

    raw = (
        np.loadtxt(
            "data/ReserveSendRates_5minutes.csv",
            skiprows=1,
            delimiter=",",
            usecols=1,
            dtype=F,
        )
        / 300
    )
    # Add a deterministic step test, preceded by 24 identical observations.
    stress = np.repeat([40.0, 160.0, 40.0], [24 + 16, 16, 16]).astype(F)
    pulses = np.array(
        [np.repeat([40.0, k, 40.0], [40, 16, 16]) for k in [120, 140, 180, 200]],
        dtype=F,
    )
    rate = np.r_[raw, stress, pulses.ravel()]
    forecast = np.r_[
        predict(raw[None, :])[0], predict(stress[None, :])[0], predict(pulses).ravel()
    ]
    np.savez(
        "env.npz",
        rate=rate.clip(10, 200),
        fcast=forecast.clip(10, 200),
        Y=surface(rate),
    )
    print("surface", rate.shape, "first forecasts", forecast[:5])


class Replay:
    def __init__(self):
        data = np.load("env.npz")
        self.y = data["Y"]
        self.rate = data["rate"]
        self.pred = data["fcast"]
        self.perf = np.load("perf.npy").astype(F)
        assert self.perf.shape == (4, 39, 20, 7, 2)
        self.fcidx = np.rint((self.pred - 10) / 5).astype(int).clip(0, 38)

    def cases(self, split, rng=None, N=24, offset=0):
        if split == "train":
            return (
                rng.integers(24, 18 * D - H + 1, N),
                rng.integers(0, 3, N),
                rng.choice([4, 9, 14, 19], N),
            )
        starts = {
            "valid": np.arange(18 * D, 24 * D, H),
            "test": np.arange(24 * D, 30 * D, H),
            "unseen": np.arange(24 * D, 30 * D, H),
            "pulse": 30 * D + 24 + 72 * np.arange(1, 5),
            "burst": np.array([30 * D + 24]),
        }[split]
        return np.array(
            np.meshgrid(
                starts,
                [3] if split == "unseen" else [0, 1, 2],
                [4, 9, 14, 19],
                indexing="ij",
            )
        ).reshape(3, -1)

    def reset(self, cases, wins=(), fixed=None):
        self.starts, self.n, self.b = [a.copy() for a in cases]
        if fixed is not None:
            self.b.fill(fixed // 10 - 1)
        self.t = self.starts - 1
        self.N = len(self.b)
        self.idx = np.arange(self.N)
        self.wins = wins
        self.hist = np.zeros((self.N, max((6, *wins)), 6), F)
        self.errors = np.zeros((self.N, 12, 7, 2), F)
        self.age = 0
        self.wei = np.full((self.N, 7, 2), 1 / 7, F)
        self.wlat = np.full(self.N, 0.5, F)
        self.obs = self.y[self.t, self.n, self.b]
        self.hist[:] = self.features()[:, None, :]
        return self.state()

    def features(self):
        return np.stack(
            [
                self.rate[self.t] / 200,
                self.pred[self.t] / 200,
                (self.b + 1) / 20,
                (self.n * 2 + 3) / 9,
                self.obs[:, 0],
                self.obs[:, 1] / 200,
            ],
            1,
        ).astype(F)

    def state(self):
        self.options = np.clip(self.b[:, None] + np.array([-1, 0, 1]), 0, 19)
        self.raw = self.perf[self.n[:, None], self.fcidx[self.t, None], self.options]
        self.pr = (self.raw * self.wei[:, None, :, :]).sum(2)
        x = self.hist[:, -1]
        parts = [x[:, [0, 2, 3, 4, 5, 1]], self.pr[:, 1, :] / np.array([1, 200], F)]
        for w in self.wins:
            h = self.hist[:, -w:]
            # Window mean, standard deviation, relative change and OLS slope
            a = np.arange(w, dtype=F) - (w - 1) / 2
            slope = (h * a[None, :, None]).sum(1) / (a @ a)
            parts.extend(
                [
                    h.mean(1),
                    h.std(1),
                    np.clip((h[:, -1] - h[:, 0]) / (h[:, 0] + 0.05), -3, 3),
                    slope,
                ]
            )
        return np.concatenate(parts, 1).astype(F)

    def weights(self):
        diff = np.abs(self.hist[:, -1, 4:] - self.hist[:, -6, 4:]) / 5
        mag = diff.sum(1)
        frac = diff[:, 0] / np.maximum(mag, 1e-8)
        u = 1 / (1 + np.exp(1 - 2 * frac))
        self.wlat = np.where(mag < 1e-8, self.wlat, u.clip(0.2, 0.8))
        return self.wlat

    def score(self):
        p = self.pr
        span = np.ptp(p, axis=1)
        scaled = (p - p.min(1)[:, None, :]) / np.maximum(span[:, None, :], 1e-7)
        s = scaled[:, :, 1] - scaled[:, :, 0]
        # Tie preference: hold, then smaller block.
        return np.where(s[:, 1] >= s.max(1) - 1e-6, 1, s.argmax(1))

    def step(self, a, omega=0.5):
        self.b = self.options[self.idx, a]
        self.t = self.t + 1
        self.obs = self.y[self.t, self.n, self.b]
        err = np.abs(self.raw[self.idx, a] - self.obs[:, None, :])
        err[:, :, 1] /= 200
        self.errors[:, self.age % 12] = err
        self.age += 1
        mae = self.errors.sum(1) / min(self.age, 12)
        sc = np.exp(-(mae - mae.min(1, keepdims=True)) / 0.05)
        self.wei = sc / sc.sum(1, keepdims=True)
        self.hist[:, :-1] = self.hist[:, 1:]
        self.hist[:, -1] = self.features()
        r = -omega * self.obs[:, 0] + (1 - omega) * self.obs[:, 1] / 200
        return self.state(), r.astype(F)


if __name__ == "__main__":
    build()
