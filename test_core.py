"""Small offline tests. These require the Python dependencies but no datasets or models."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
import torch

import sa_dw_dqn as policy
from bench import TRAIN_SEED, VAL_SEED, EVAL_SEED, workloads
from bounds import tiny_check
from independent_check import constrained_argmax
from report import DYNAMIC, ABL, FIX, metrics


class ReplayTests(TestCase):
    def test_benchmark_design(self):
        self.assertEqual(len(set([TRAIN_SEED, VAL_SEED, EVAL_SEED])), 3)
        self.assertEqual(len(set(DYNAMIC + FIX)), 33)
        self.assertFalse(set(DYNAMIC + FIX).intersection(ABL))
        self.assertEqual(len(set(policy.CANDIDATES)), 32)
        self.assertEqual(policy.chosen, "SA-DW-DQN")
        self.assertEqual(policy.config["alpha"], 0.25)
        self.assertAlmostEqual(metrics(np.array([[0.2, 100.0]]))[0, 2], 0.15)
        a = workloads(EVAL_SEED, 1, 48)
        self.assertEqual(a.shape, (4, 72))
        np.testing.assert_array_equal(a, workloads(EVAL_SEED, 1, 48))

    def test_actions_are_constrained(self):
        # Greedy unconstrained selection would immediately jump to the last block.
        rng = np.random.default_rng(31)
        q = rng.normal(size=(2, 8, 20)).astype(np.float32)
        q[:, 0, :] = np.arange(20)
        q[:, 3, :] = 0
        starts = np.repeat([1, 10], 4)
        nodes = np.repeat([0, 1], 4)
        initial = np.tile([4, 9, 14, 19], 2)
        env = SimpleNamespace(rate=np.zeros(19), y=np.zeros((19, 2, 20, 2)))
        suite = (env, (starts, nodes, initial), 8)
        trace = policy.roll(suite, (None, None, nodes), q)
        blocks = trace[:, :, 1].astype(int) // 10 - 1
        self.assertTrue(
            (abs(np.diff(blocks, axis=1, prepend=initial[:, None])) <= 1).all()
        )
        np.testing.assert_array_equal(blocks, constrained_argmax(q, initial))

    def test_predictions_do_not_read_future_load(self):
        loads = workloads(VAL_SEED, 1, 48)[0].copy()
        env = SimpleNamespace(rate=loads, pred=loads.copy())

        # Vary future inputs, holding the forecast available at the decision point fixed.
        def calibration_query(r, n, sig):
            return np.broadcast_to(r[:, None, None], (len(r), 20, 2))

        with patch.object(policy, "model", side_effect=calibration_query):
            args = (env, np.array([30]), np.array([0]), policy.chosen)
            before = policy.policy_state(*args)
            env.rate[31:] = 199.0
            env.pred[31:] = 10.0
            after = policy.policy_state(*args)
        for x, y in zip(before, after):
            np.testing.assert_array_equal(x, y)

    def test_oracle_against_exhaustive_search(self):
        tiny_check()

    def test_residual_shape_and_centering(self):
        net = policy.Residual()
        self.assertEqual(net(torch.zeros(3, 55)).shape, (3, 20))
        self.assertTrue(torch.allclose(net(torch.zeros(3, 55)).sum(1), torch.zeros(3)))


if __name__ == "__main__":
    main()
