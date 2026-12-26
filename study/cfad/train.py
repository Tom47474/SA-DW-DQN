"""Only CFAD. Select on validation, then evaluate a frozen selection separately."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import CFAD

BASE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
DATA = ("Reserve", "BTCUSDT", "Mempool")
CONFIGS = {
    "global": ("linear", False, 0.0),
    "local": ("linear", True, 0.0),
    "root": ("root", True, 0.0),
    "log": ("log", True, 0.0),
    "mixed": ("linear", True, 0.25),
    "root_global": ("root", False, 0.0),
}
CONFIGS.update(
    {
        "phase": ("linear", False, 0.0),
        "phase_local": ("linear", True, 0.0),
        "phase_root": ("root", True, 0.0),
        "phase_full": ("linear", False, 0.0),
        "log_full": ("log", True, 0.0),
        "log_robust": ("log", True, 0.5),
        "log_global": ("log", False, 0.0),
        "root_robust": ("root", True, 0.5),
    }
)
CONFIGS.update(
    {
        "phase_ridge": ("linear", False, 0.0),
        "phase_l1_ridge": ("linear", False, 0.4),
        "phase_norm_full": ("linear", True, 0.0),
        "phase_sqrt_full": ("root", False, 0.0),
        "log_mix": ("log", False, 0.25),
        "log_mix_local": ("log", True, 0.25),
        "log_mix_full": ("log", True, 0.25),
        "log_l1": ("log", True, 0.8),
    }
)
torch.set_num_threads(1)


def cycle(x):
    # Candidate periods must permit a complete history of four and six targets.
    d = np.diff(x[:5184])
    corrs = [(float(np.corrcoef(d[k:], d[:-k])[0, 1]), k) for k in range(6, 45)]
    peak, lag = max(corrs)
    return (lag, peak) if peak > 0.2 else (0, 0.0)


def data(ds, final=False):
    path = BASE.parent / "inputs" / f"{ds}_5min.csv"
    n = (8640 if ds == "Reserve" else 8928) - 1728
    x = np.loadtxt(
        path, skiprows=1, usecols=4, delimiter=",", max_rows=None if final else n
    )
    assert len(x) == n + (1728 if final else 0)
    return x, n


def prepare(ds, config, seed, final=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, n = data(ds, final)
    space, local, mix = CONFIGS[config]
    period, strength = cycle(x) if config.startswith("phase") else (0, 0.0)
    model = CFAD(
        space,
        local,
        period=period,
        strength=strength,
        direct=config.endswith(("_full", "_ridge")),
    )
    v = model.transform(torch.tensor(x, dtype=torch.float64))
    mu, sd = v[:5184].mean().item(), v[:5184].std(unbiased=False).item()
    seq = ((v - mu) / sd).float().unfold(0, 54, 1)
    return model, seq, x, n, mu, sd, mix


def metrics(err):
    return {"mae": float(np.mean(abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}


@torch.inference_mode()
def forecast(m, x, mu, sd):
    m.eval()
    pred = torch.cat([m(q) for q in x.split(256)])
    y = m.inverse(pred.double() * sd + mu).clamp_min(0)
    # A run of empty intervals has no evidence of renewed arrivals.
    idle = (x[:, -3:] == float(-mu / sd)).all(dim=1, keepdim=True)
    return torch.where(idle, 0.0, y).numpy()


def fit(ds, config, seed, folder):
    m, seq, raw, _n, mu, sd, mix = prepare(ds, config, seed)
    train = seq[: 5184 - 53]
    val = seq[5184 - 48 :]
    truth = np.lib.stride_tricks.sliding_window_view(raw[5184:], 6)
    assert len(train) == 5131 and len(val) == len(truth)
    if config.endswith("_ridge"):
        # Warm-start the direct residual path from training windows only.
        with torch.no_grad():
            z = train[:, :48]
            a = (z - z[:, -4:].mean(1, keepdim=True)).double()
            resid = (train[:, 48:] - m(z)).double()
            gram = a.T @ a
            gram += torch.eye(48) * gram.diag().mean() * 0.02
            m.skip.weight.copy_(torch.linalg.solve(gram, a.T @ resid).T)
    opt = torch.optim.Adam(m.parameters(), lr=0.002)
    curve = []
    best = float("inf")
    start = time.monotonic()
    for epoch in range(1, 13):
        m.train()
        for ix in torch.randperm(len(train)).split(128):
            b = train[ix]
            err = m(b[:, :48]) - b[:, 48:]
            loss = (1 - mix) * err.square().mean() + mix * err.abs().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        scores = metrics(forecast(m, val[:, :48], mu, sd) - truth)
        curve.append(scores)
        if scores["rmse"] < best:
            best = scores["rmse"]
            chosen = epoch
            state = copy.deepcopy(m.state_dict())
        if epoch - chosen >= 3:
            break
    elapsed = time.monotonic() - start
    tag = f"{ds}_{config}_{seed}"
    torch.save(state, folder / (tag + ".pt"))
    row = dict(
        dataset=ds,
        seed=seed,
        config=config,
        mu=mu,
        sd=sd,
        sec=elapsed,
        params=sum(p.numel() for p in m.parameters()),
        best_epoch=chosen,
        valid=curve,
        **curve[chosen - 1],
    )
    (folder / (tag + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))
    return row


def validate(ds, configs, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for config in configs:
        rows = []
        for seed in SEEDS:
            path = folder / f"{ds}_{config}_{seed}.json"
            rows.append(
                json.loads(path.read_text())
                if path.exists()
                else fit(ds, config, seed, folder)
            )
        print(
            ds,
            config,
            *[
                round(float(np.mean([r[k] for r in rows])), 6)
                for k in ["mae", "rmse", "sec"]
            ],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATA)
    parser.add_argument(
        "--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS)
    )
    parser.add_argument("--folder", type=Path, default=BASE / "validation")
    args = parser.parse_args()
    validate(args.dataset, args.configs, args.folder)
