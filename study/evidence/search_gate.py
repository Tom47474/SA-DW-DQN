"""Controlled six-step gate trials. Only pre-test data enter model selection."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cfad"))
import train

BASE = train.CFAD
DEST = ROOT / "gates"
DEST.mkdir(exist_ok=True)


class GateCFAD(BASE):
    """Residual distributor: retain a quarter of the path regardless of gate."""

    kind = "base"

    def forward(self, history):
        if self.kind == "volatility":
            short = history[:, -6:].std(1, unbiased=False)
            long = history.std(1, unbiased=False)
            self.shift = torch.tanh(short / long.clamp_min(1e-5) - 1)[:, None, None]
        else:
            self.shift = 0
        handle = self.gate.register_forward_hook(self.adjust)
        try:
            return super().forward(history)
        finally:
            handle.remove()

    def adjust(self, layer, args, z):
        if self.kind == "open":
            return torch.full_like(z, 40)
        if self.kind == "base":
            return z
        weight = 0.25 + 0.75 * (z + self.shift).sigmoid()
        return torch.logit(weight, eps=1e-6)


def main():
    train.CFAD = GateCFAD
    selection = json.loads((train.BASE / "selection.json").read_text())
    rows = []
    for ds in train.DATA:
        config = selection[ds]["config"]
        for kind in ["base", "open", "residual", "volatility"]:
            GateCFAD.kind = kind
            directory = DEST / kind
            directory.mkdir(exist_ok=True)
            for seed in train.SEEDS:
                tag = f"{ds}_{config}_{seed}"
                folder = train.BASE / "validation" if kind == "base" else directory
                fn = folder / (tag + ".json")
                if not fn.exists():
                    assert kind != "base"
                    train.fit(ds, config, seed, folder)
                row = json.loads(fn.read_text())
                m, seq, _, _, *other = train.prepare(ds, config, seed)
                m.load_state_dict(torch.load(folder / (tag + ".pt"), weights_only=True))
                outputs = []
                hook = m.gate.register_forward_hook(
                    lambda l, a, x: outputs.append(x.detach())
                )
                with torch.no_grad():
                    m(seq[5184 - 48 :, :48])
                hook.remove()
                w = m.adjust(None, None, outputs[0]).sigmoid()
                rows.append(
                    [
                        ds,
                        kind,
                        seed,
                        row["mae"],
                        row["rmse"],
                        float(w.mean()),
                        float(((w < 0.05) | (w > 0.95)).float().mean()),
                    ]
                )
            print(ds, kind, np.mean([r[3:] for r in rows[-3:]], axis=0), flush=True)
    with (DEST / "validation.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("dataset,mode,seed,mae,rmse,gate_mean,gate_extreme".split(","))
        w.writerows(rows)
    # Uniform architectural replacement requires non-worse MAE and RMSE on each series.
    scores = np.array([r[3:5] for r in rows]).reshape(3, 4, 3, 2).mean(2)
    print("admissible", np.all(scores <= scores[:, :1], axis=(0, 2)))


if __name__ == "__main__":
    main()
