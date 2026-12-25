"""Separate validation-only risk control benchmark for BPD3 and BPD4."""

import numpy as np

from protocol import DATA, OUTPUT, SEEDS, TARGETS, data, save
from valid import score


def calibrate(ds):
    _x, y, _, _tr, va, _te = data(ds)
    # Combine the local ensemble with its uniform mean and a complementary
    # LearningChain predictor. No test outcome is used to choose the mixture.
    for i, key in enumerate(TARGETS):
        matrices = []
        for seed in SEEDS:
            matrices.append(
                np.column_stack(
                    [
                        np.r_[z["valid"], z["test"]]
                        for z in [
                            np.load(OUTPUT / ds / name / f"{key}_{seed}.npz")
                            for name in ("Cooperative", "Equal", "LearningChain")
                        ]
                    ]
                )
            )
        weights = (
            np.array([(a, b, 10 - a - b) for a in range(5, 11) for b in range(11 - a)])
            / 10
        )
        valid = np.mean(
            [[score(y[va, i], (m[: len(va)] @ w)) for w in weights] for m in matrices],
            0,
        )
        # Limit deviation from the original, favor RMSE on held-out validation rows.
        loss = (valid / valid.min(0)) @ np.array([0.15, 0.7, 0.15])
        pick = np.argmin(loss + 0.005 * (1 - weights[:, 0]))
        for seed, m in zip(SEEDS, matrices):
            z = m @ weights[pick]
            save(
                ds,
                "Calibrated",
                key,
                seed,
                z[: len(va)],
                z[len(va) :],
                {"weights": weights[pick].tolist()},
            )
        print(ds, key, weights[pick])


if __name__ == "__main__":
    assert DATA == ["BPD3", "BPD4"]
    for ds in DATA:
        calibrate(ds)
