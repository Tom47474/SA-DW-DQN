"""Read-only check of the frozen SA-DW-DQN policy. Run python -B independent_check.py
in this directory. This reuses the workload generator, forecast and SA-DW-DQN model,
but implements the constrained decision rule and CSV scoring independently.
No training, parameter selection on the test data, or file writes.
"""

import sys

sys.dont_write_bytecode = True
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import sa_dw_dqn as policy
import bench
import numpy as np
import torch

SEEDS = [17, 29, 43, 61, 83, 97, 109, 127, 137, 151]
H = 288
RESULTS = Path("results/fresh")
CSV = Path("data/HFBTP.csv")


def check_selection():
    """If search logs are present, reconstruct validation ranking before reading fresh results."""
    assert (
        sha256(CSV.read_bytes()).hexdigest()
        == "f70fad156d595310913b7a4a219bd60fddfcd2f26106f16295d114e4aa49f899"
    )
    selected = json.loads(Path("config.json").read_text())
    assert selected["settings"] == json.loads(json.dumps(policy.TRIALS["SA-DW-DQN"]))
    assert SEEDS == policy.SEEDS
    if not Path("validation.csv").exists():
        print("Checking actions and metrics only. No search logs requested.")
        return selected["alpha"]
    with open("validation.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    models = set(policy.CANDIDATES)
    alphas = (0.25, 0.5, 0.75, 1.0)
    assert len(rows) == 128 and len(models) == 32
    assert {(r["model"], float(r["alpha"])) for r in rows} == set(
        product(models, alphas)
    )
    scores = {}
    for row in rows:
        name, alpha = row["model"], row["alpha"]
        logs = [json.loads(Path(f"fit/{name}_{s}.json").read_text()) for s in SEEDS]
        for log in logs:
            assert log["step"] == max(log["checks"], key=lambda c: c[-1])[0]
        vals = np.array([log["scan"][alpha] for log in logs])
        j = ((vals[:, 1] + vals[:, 4]) / 200 - vals[:, 0] - vals[:, 3]) / 4
        np.testing.assert_allclose(j, vals[:, 6], rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            [j.mean(), j.std(ddof=1)],
            [float(row[k]) for k in ("J", "sdJ")],
            rtol=0,
            atol=1e-13,
        )
        scores[name, float(alpha)] = j.mean()
    winner = max(scores, key=scores.get)
    assert winner == (selected["model"], selected["alpha"]) == ("SA-DW-DQN", 0.25)
    assert abs(scores[winner] - 0.08948241820924581) < 1e-13
    print(f"Validation OK: {len(scores)} settings, {winner}, J={scores[winner]:.12f}")
    return selected["alpha"]


def responses(rates):
    """Reconstruct latency and throughput using the raw measurements only."""
    src = np.loadtxt(CSV, delimiter=",", skiprows=1)
    y = np.empty((*rates.shape, 3, 20, 2), np.float32)
    for node, block in product(range(3), range(20)):
        rows = src[(src[:, 2] == node * 2 + 3) & (src[:, 1] == 10 * (block + 1))]
        assert len(rows) == 39
        x = sorted(set(rows[:, 0]))
        for k, col in enumerate((4, 3)):
            values = [rows[rows[:, 0] == a, col].mean() for a in x]
            y[:, :, node, block, k] = np.interp(rates, x, values)
    return y


def constrained_argmax(values, initial):
    """Mask all unreachable sizes, with ties resolved in favor of the smaller size."""
    b = initial.copy()
    result = np.empty((len(b), values.shape[1]), dtype=np.uint8)
    for tick in range(values.shape[1]):
        reachable = abs(b[:, None] - np.arange(20)) <= 1
        score = np.repeat(values[:, tick, :], 4, axis=0)
        b = np.where(reachable, score, -np.inf).argmax(1)
        result[:, tick] = b
    return result


@torch.no_grad()
def main():
    alpha = check_selection()
    rates = bench.workloads(54021531, 24, H)
    assert rates.shape == (96, 24 + H)
    env = SimpleNamespace(
        rate=rates.ravel(), pred=bench.predict(rates).clip(10, 200).ravel()
    )
    cases = np.array(
        list(product(24 + np.arange(96) * (H + 24), range(3), [4, 9, 14, 19]))
    ).T
    starts, nodes, initial = cases
    times = starts[:, None] + np.arange(H)
    with np.load(RESULTS / "Cases.npz") as saved:
        assert saved["H"].item() == H
        np.testing.assert_array_equal(saved["cases"], cases)
        np.testing.assert_array_equal(saved["load"], env.rate[times])
        np.testing.assert_array_equal(saved["forecast"], env.pred[times - 1])
    # Each set of four initial sizes shares the same exogenous observations.
    x, prior = policy.trend(
        env, times[::4].ravel() - 1, nodes[::4].repeat(H), "SA-DW-DQN"
    )
    x = torch.from_numpy(x)
    response = responses(rates[:, 24:])
    with np.load(RESULTS / "SA-DW-DQN.npz") as saved:
        act, lt = saved["act"], saved["lt"]
    assert act.shape == (10, 1152, H) and lt.shape == (10, 1152, 2)
    path = (np.arange(len(initial)) // 12)[:, None]
    checked = []
    for i, seed in enumerate(SEEDS):
        net = policy.Residual()
        net.load_state_dict(
            torch.load(
                f"fit/SA-DW-DQN_{seed}.pt", map_location="cpu", weights_only=True
            )
        )
        score = prior + alpha * net.eval()(x).numpy()
        assert np.isfinite(score).all()
        blocks = constrained_argmax(score.reshape(-1, H, 20), initial)
        np.testing.assert_array_equal(act[i], blocks, err_msg=f"actions, seed {seed}")
        window = response[path, np.arange(H), nodes[:, None], blocks]
        means = window.mean(axis=1, dtype=np.float64)
        np.testing.assert_array_equal(lt[i], means, err_msg=f"latency/TPS, seed {seed}")
        checked.append(means)
        l, tps = means.mean(0)
        print(f"{seed:3d} OK   L={l:.9f}   TPS={tps:.9f}   J={(tps / 200 - l) / 2:.9f}")
    l, tps = np.mean(checked, axis=(0, 1))
    print(
        f"PASS: {act.size:,} actions and {lt.size // 2:,} trajectory metric pairs agree exactly."
    )
    print(f"L={l:.12f}   TPS={tps:.12f}   J={(tps / 200 - l) / 2:.12f}")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable consistency checks.")
    main()
