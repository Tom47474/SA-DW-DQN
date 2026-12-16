from report import ALL, TYPES, metrics, write
import numpy as np


def summarize():
    rng = np.random.default_rng(148645)
    it = 5000
    wp = (
        np.concatenate(
            [rng.multinomial(24, np.full(24, 1 / 24), size=it) for _ in TYPES], axis=1
        )
        / 96
    )
    ws = rng.multinomial(10, np.full(10, 0.1), size=it) / 10

    def arr(m):
        a = metrics(np.load("transfer/" + m + ".npz")["lt"])
        return a.reshape(len(a), 96, 4, 3).mean(2)

    b = arr("Online")
    out = []
    for m in ["Online", *ALL]:
        if m == "Cold":
            continue
        a = arr(m)
        delta = (b - a)[:, :, 2]
        ci = np.percentile(np.sum(wp * (ws @ delta), axis=1), [2.5, 97.5])
        out.append([m, *a.mean((0, 1)), delta.mean(), *ci])
    write(
        "transfer/summary", "model L TPS J dJ lo hi", sorted(out, key=lambda r: -r[3])
    )


if __name__ == "__main__":
    summarize()
