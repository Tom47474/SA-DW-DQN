import ast
import copy
import os
import random
import sys
import time
from pathlib import Path

from protocol import BASE, DATA, NAMES, OUTPUT, SEEDS, TARGETS, data, save

S = Path(os.getenv("S", BASE / "upstream"))
sys.path[:0] = [
    str(S / d)
    for d in [
        "deps",
        "TALENT",
        "GRANDE",
        "pytabkit",
        "xRFM",
        "CG-CLR",
        "tabm",
        "rtdl-num-embeddings/package",
    ]
]
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


def build(name, d, ds):
    if name == "LearningChain":
        # Load only the upstream backbone; omit Lightning CLI and global paths.
        path = (
            S
            / "LearningChain/BlockchainPerformancePrediction/ensemble/light_ensemble.py"
        )
        tree = ast.parse(path.read_text())
        tree.body = [
            a for a in tree.body if isinstance(a, ast.ClassDef) and a.name == "Backbone"
        ]
        env = {"torch": torch, "nn": nn, "Dataset": ds}
        exec(compile(tree, str(path), "exec"), env)  # noqa: S102 - pinned source verified by restore.py
        return env["Backbone"]()
    if name == "TabM":
        from tabm import TabM

        return TabM.make(
            n_num_features=d, d_out=1, k=16, d_block=96, n_blocks=3, dropout=0.1
        )
    if name == "CG-CLR":
        from model_module import CGCLR

        return CGCLR(d, 16, 1, [64, 64], 0.05)
    if name == "TabR":
        from tabr_cpu import load_tabr

        TabR = load_tabr(S)
        return TabR(
            n_num_features=d,
            n_cat_features=0,
            n_classes=1,
            num_embeddings=None,
            d_main=64,
            d_multiplier=2,
            encoder_n_blocks=0,
            predictor_n_blocks=1,
            mixer_normalization="auto",
            context_dropout=0.1,
            dropout0=0.1,
            dropout1=0.0,
            normalization="LayerNorm",
            activation="ReLU",
        )
    if name == "ModernNCA":
        from TALENT.model.models.modernNCA import ModernNCA

        return ModernNCA(
            d_in=d,
            d_num=d,
            d_out=1,
            dim=64,
            dropout=0.05,
            d_block=128,
            n_blocks=1,
            num_embeddings=None,
            temperature=0.25,
            sample_rate=1.0,
        )
    if name == "MLP-PLR":
        from rtdl_num_embeddings import PeriodicEmbeddings

        return nn.Sequential(
            PeriodicEmbeddings(
                d,
                16,
                n_frequencies=32,
                frequency_init_scale=0.1,
                activation=True,
                lite=False,
            ),
            nn.Flatten(),
            nn.Linear(d * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
    raise ValueError(name)


def fit(name, ds, X, Y, V, Z, Q, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if name in ["RealMLP", "GRANDE", "xRFM"]:
        if name == "RealMLP":
            from pytabkit import RealMLP_TD_Regressor

            m = RealMLP_TD_Regressor(
                device="cpu",
                n_threads=1,
                random_state=seed,
                n_epochs=128,
                batch_size=128,
            )
        if name == "GRANDE":
            from GRANDE import GRANDERegressor

            m = GRANDERegressor(
                device="cpu",
                n_threads=1,
                random_state=seed,
                epochs=128,
                batch_size=128,
                n_estimators=128,
                depth=5,
                early_stopping_epochs=20,
                compile_model=False,
            )
        if name == "xRFM":
            from xrfm import xRFM

            m = xRFM(device="cpu", tuning_metric="mse", random_state=seed, n_threads=1)
            Y = Y[:, None]
            Z = Z[:, None]
        m.fit(X, Y, V, Z)
        return np.asarray(m.predict(Q)).reshape(-1), {}
    m = build(name, X.shape[1], ds)
    opt = torch.optim.AdamW(
        m.parameters(), lr=0.003 if name != "CG-CLR" else 0.01, weight_decay=1e-5
    )
    x, y, v, z, q = [torch.tensor(r, dtype=torch.float32) for r in (X, Y, V, Z, Q)]

    def forward(a, ix=None):
        loss = 0.0
        if name in ["TabR", "ModernNCA"]:
            mask = torch.ones(len(x), dtype=torch.bool)
            if ix is not None:
                mask[ix] = False
            label = y[ix] if ix is not None else None
            if name == "TabR":
                r = m(
                    x_num=a,
                    x_cat=None,
                    y=label,
                    candidate_x_num=x[mask],
                    candidate_x_cat=None,
                    candidate_y=y[mask],
                    context_size=32,
                    is_train=ix is not None,
                )
            else:
                r = m(a, label, x[mask], y[mask], ix is not None)
        elif name == "CG-CLR":
            u, w, _, r = m(a)
            loss = (
                2
                * ((torch.cat([a, torch.ones((len(a), 1))], 1) * (u - w)).sum(1))
                .square()
                .mean()
            )
        else:
            r = m(a)
        return r.reshape(len(a), -1), loss

    history = []
    best = np.inf
    for epoch in range(128):
        m.train()
        for ix in torch.randperm(len(x)).split(128):
            r, extra = forward(x[ix], ix)
            loss = (r - y[ix, None]).square().mean() + extra
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5)
            opt.step()
        m.eval()
        with torch.no_grad():
            err = float((forward(v)[0].mean(1) - z).square().mean())
        history.append(err)
        if err < best:
            best = err
            state = copy.deepcopy(m.state_dict())
            pick = epoch
        if epoch - pick >= 20:
            break
    m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        pred = forward(q)[0].mean(1).numpy()
    if name == "LearningChain":
        from sklearn.ensemble import (
            BaggingRegressor,
            GradientBoostingRegressor,
            RandomForestRegressor,
        )
        from sklearn.neighbors import KNeighborsRegressor

        methods = [
            GradientBoostingRegressor(random_state=seed),
            RandomForestRegressor(random_state=seed),
            BaggingRegressor(random_state=seed),
            KNeighborsRegressor(),
        ]
        pred = np.mean([pred] + [reg.fit(X, Y).predict(Q) for reg in methods], 0)
    return pred, {"valid_mse": history, "best_epoch": pick + 1}


def run(ds, name, seed):
    x, y, _, tr, va, te = data(ds)
    x = (x - x[tr].mean(0)) / x[tr].std(0)
    for i, key in enumerate(TARGETS):
        if (OUTPUT / ds / name / f"{key}_{seed}.npz").exists():
            continue
        mu, sd = y[tr, i].mean(), y[tr, i].std()
        start = time.monotonic()
        p, meta = fit(
            name,
            ds,
            x[tr],
            (y[tr, i] - mu) / sd,
            x[va],
            (y[va, i] - mu) / sd,
            x[np.r_[va, te]],
            seed,
        )
        p = p * sd + mu
        assert len(p) == len(va) + len(te)
        meta.update(seconds=time.monotonic() - start)
        save(ds, name, key, seed, p[: len(va)], p[len(va) :], meta)
        print(ds, name, key, seed, round(meta["seconds"], 2), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        assert name in NAMES
        for ds in DATA[::-1]:
            for seed in SEEDS:
                run(ds, name, seed)
