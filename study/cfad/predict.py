"""Predict six future rates from exactly 48 non-negative five-minute rates."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .model import CFAD
else:
    from model import CFAD

BASE = Path(__file__).resolve().parent


def predict(dataset, history, seed=17, root=BASE):
    """Return [6] for a single history, [batch,6] for a batch. Units are events/s."""
    root = Path(root)
    entry = json.loads((root / "selection.json").read_text())[dataset]
    expected = entry["weights"][str(seed)]
    tag = f"{dataset}_{entry['config']}_{seed}"
    weights = root / "validation" / (tag + ".pt")
    if sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError("Weight checksum mismatch")
    meta = json.loads((root / "validation" / (tag + ".json")).read_text())
    spec = json.loads((root / "inference.json").read_text())[dataset]
    if spec["config"] != entry["config"]:
        raise ValueError("Incompatible inference configuration")
    x = torch.as_tensor(np.asarray(history), dtype=torch.float64)
    if (
        x.ndim not in (1, 2)
        or x.shape[-1] != 48
        or not torch.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("Expected finite, nonnegative [48] or [batch,48] rates.")
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        m = CFAD(**spec["model"])
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        m.eval()
        rates = x.reshape(-1, 48)
        z = ((m.transform(rates) - meta["mu"]) / meta["sd"]).float()
        pred = m.inverse(m(z).double() * meta["sd"] + meta["mu"]).clamp_min(0)
        pred[(rates[:, -3:] == 0.0).all(1)] = 0.0
        return (pred[0] if x.ndim == 1 else pred).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["Reserve", "BTCUSDT", "Mempool"])
    parser.add_argument("history", nargs=48, type=float)
    parser.add_argument("--seed", type=int, choices=[17, 29, 43], default=17)
    args = parser.parse_args()
    print(json.dumps(predict(args.dataset, args.history, args.seed).tolist()))
