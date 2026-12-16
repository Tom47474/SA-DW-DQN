"""Re-train CFAD from the local five-minute counts, or import predict(rates).

At index t the prediction is for t+1, conditional only on indices <= t.
Each row of a batch is a distinct trajectory. No history crosses rows.
"""

import csv
import datetime as dt
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ReserveSendRates_5minutes.csv"
WEIGHTS = ROOT / "cfad.pt"
REPORT = ROOT / "cfad_metrics.json"
DAY = 288
TRAIN_END, VALID_END, TEST_END = 18 * DAY, 24 * DAY, 30 * DAY
LENGTH, WIDTH = 24, 12
DILATIONS = (1, 2, 4, 5)
SEED, BATCH_SIZE, LR = 2026, 128, 0.002
MAX_EPOCHS, PATIENCE = 40, 7
torch.set_num_threads(1)


def read_tps():
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != TEST_END:
        raise ValueError("Expected exactly 30 days of 5-minute counts.")
    start = dt.datetime(2014, 9, 1)
    for i, row in enumerate(rows):
        if dt.datetime.strptime(row["Time"], "%Y-%m-%d %H:%M") != start + dt.timedelta(
            minutes=(i + 1) * 5
        ):
            raise ValueError(f"Missing or unordered 5-minute bins near row {i + 2}")
    return np.array([float(r["Number"]) / 300 for r in rows], dtype=np.float32)


class CFADM(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        # The two 3-tap filters preserve the length of this history-only window.
        self.aggregate = nn.Sequential(
            nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation),
            nn.ReLU(),
            nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation),
            nn.ReLU(),
        )
        self.gate = nn.Conv1d(2 * width, width, 1)
        self.distribute = nn.Conv1d(2 * width, width, 1)

    def forward(self, x):
        z = torch.cat((self.aggregate(x), x), dim=1)
        return torch.sigmoid(self.gate(z)) * self.distribute(z)


class CFAD(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, WIDTH, 1),
            *(CFADM(WIDTH, d) for d in DILATIONS),
            nn.Conv1d(WIDTH, 1, 1),
        )

    def forward(self, history):
        return self.net(history[:, None, :])[:, 0, -1]


@functools.lru_cache(maxsize=1)
def _load():
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    # Instantiating a predictor must not perturb another algorithm's RNG state.
    with torch.random.fork_rng(devices=[]):
        model = CFAD().eval()
        model.load_state_dict(ckpt["state_dict"])
    return model, ckpt["mean"], ckpt["std"]


@torch.inference_mode()
def predict(rates):
    """Return float32 CFAD one-step-ahead predictions in TPS of shape (N,T)."""
    data = np.asarray(rates, dtype=np.float32)
    if data.ndim != 2 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError("Expected nonempty finite rates with shape (N,T).")
    model, mean, std = _load()
    normalized = (data - mean) / std
    prefix = np.pad(normalized, ((0, 0), (LENGTH - 1, 0)), mode="edge")
    hist = torch.from_numpy(prefix).unfold(1, LENGTH, 1).reshape(-1, LENGTH)
    out = torch.cat([model(b.contiguous()) for b in hist.split(512)])
    return (out * std + mean).clamp_min(0).numpy().reshape(data.shape)


def metrics(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    e = np.asarray(yhat, dtype=np.float64) - y
    return {
        "count": len(y),
        "mae_tps": float(np.mean(abs(e))),
        "rmse_tps": float(np.sqrt(np.mean(e**2))),
        "mape_percent": float(100 * np.mean(abs(e) / y)),
    }


def train():
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    tps = read_tps()
    mean, std = float(tps[:TRAIN_END].mean()), float(tps[:TRAIN_END].std())
    z = torch.from_numpy((tps - mean) / std)
    # Target times are chronological. Test targets are never training inputs.
    x = z.unfold(0, LENGTH, 1)[:-1].contiguous()
    y = z[LENGTH:]
    n_train, n_until_val = TRAIN_END - LENGTH, VALID_END - LENGTH
    vx, vy = x[n_train:n_until_val], y[n_train:n_until_val]
    model = CFAD()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    best, chosen, checkpoint = float("inf"), 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_sum = 0.0
        for idx in torch.randperm(n_train).split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            train_sum += float(loss.detach()) * len(idx)
        model.eval()
        with torch.inference_mode():
            pv = torch.cat([model(b) for b in vx.split(512)])
            val = float(loss_fn(pv, vy))
        history.append(
            {
                "epoch": epoch,
                "train_mse_z": train_sum / n_train,
                "validation_mse_z": val,
            }
        )
        if val < best:
            best, chosen = val, epoch
            checkpoint = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(
            f"Epoch {epoch:2d}  validation RMSE = {val**0.5 * std:.4f} TPS", flush=True
        )
        if epoch - chosen >= PATIENCE:
            break
    torch.save(
        {"state_dict": checkpoint, "mean": mean, "std": std, "best_epoch": chosen},
        WEIGHTS,
    )
    _load.cache_clear()
    forecast = predict(tps[None, :])[0]
    summary = dict(
        data_file=DATA.name,
        sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        units="TPS = 5-minute counts / 300 s",
        seed=SEED,
        pytorch=str(torch.__version__),
        cpu_threads=torch.get_num_threads(),
        numpy=np.__version__,
        history_length=LENGTH,
        hidden_width=WIDTH,
        dilations=list(DILATIONS),
        kernel_sizes=[3, 3],
        parameters=sum(p.numel() for p in model.parameters()),
        train_tps_mean=mean,
        train_tps_std=std,
        batch_size=BATCH_SIZE,
        optimizer="Adam",
        lr=LR,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        best_epoch=chosen,
        selection_criterion="minimum validation MSE, training-only z scores",
        history=history,
    )
    for name, a, b in (
        ("train", LENGTH, TRAIN_END),
        ("validation", TRAIN_END, VALID_END),
        ("test", VALID_END, TEST_END),
    ):
        summary[name] = {
            "target_indices_half_open": [a, b],
            "cfad": metrics(tps[a:b], forecast[a - 1 : b - 1]),
            "persistence": metrics(tps[a:b], tps[a - 1 : b - 1]),
        }
        print(name, summary[name], flush=True)
    REPORT.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    train()
