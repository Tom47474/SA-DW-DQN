"""Protocol checks using the archived CFAD checkpoints only."""

import json
import unittest

import numpy as np
import torch

from predict import predict
from train import BASE, DATA, SEEDS, cycle, forecast, prepare


class TestCFAD(unittest.TestCase):
    def test_frozen_forecasts(self):
        locked = json.loads((BASE / "selection.json").read_text())
        for ds in DATA:
            cfg = locked[ds]["config"]
            for seed in SEEDS:
                m, z, x, n, mu, sd, _ = prepare(ds, cfg, seed, True)
                m0, z0, _, n0, mu0, sd0, _ = prepare(ds, cfg, seed)
                self.assertEqual((n, mu, sd, m.period), (n0, mu0, sd0, m0.period))
                torch.testing.assert_close(z[: len(z0)], z0)
                weights = BASE / "validation" / f"{ds}_{cfg}_{seed}.pt"
                m.load_state_dict(
                    torch.load(weights, weights_only=True, map_location="cpu")
                )
                hist = z[n - 48 :, :48]
                with np.load(BASE / "test" / f"{ds}_{seed}.npz") as f:
                    y = f["arr"][1]
                np.testing.assert_allclose(
                    forecast(m, hist, mu, sd), y, atol=1e-5, rtol=1e-5
                )
                # No dependence on other evaluation windows or future input rows.
                np.testing.assert_allclose(
                    forecast(m, hist[:1], mu, sd), y[:1], atol=1e-5, rtol=1e-5
                )
                altered = x.copy()
                altered[n:] = 1e6
                self.assertEqual(cycle(x), cycle(altered))
                first = (m.transform(torch.tensor(altered[n - 48 : n])) - mu) / sd
                torch.testing.assert_close(hist[0], first.float())
                raw_hist = np.lib.stride_tricks.sliding_window_view(x[n - 48 :], 48)[
                    :1723
                ].copy()
                np.testing.assert_allclose(
                    predict(ds, raw_hist, seed), y, atol=1e-5, rtol=1e-5
                )
                self.assertTrue(np.all(y >= 0))
                with self.assertRaises(ValueError):
                    m(hist[:1, :47])


if __name__ == "__main__":
    unittest.main()
