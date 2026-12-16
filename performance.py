"""Tabulate the seven independent predictors used by the block-size controller.

Run using python performance.py. The table has physical units and
contains no labels, no online weights and no fitted 9-orderer observations.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import sysconfig

# Restrict native pools as well as scikit-learn estimators to one CPU thread.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"
if sys.platform == "darwin" and __name__ == "__main__":
    # On macOS the XGBoost wheel expects an OpenMP runtime. Use the sklearn
    # wheel's existing copy in this process only if it is available.
    library = Path(sysconfig.get_path("platlib")) / "sklearn" / ".dylibs"
    key = "DYLD_FALLBACK_LIBRARY_PATH"
    if (library / "libomp.dylib").is_file() and str(library) not in os.environ.get(
        key, ""
    ).split(":"):
        os.environ[key] = str(library) + (
            ":" + os.environ[key] if os.getenv(key) else ""
        )
        os.execv(sys.executable, [sys.executable, *sys.argv])

import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import (
    BaggingRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, BayesianRidge
import xgboost
from xgboost import XGBRegressor

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "HFBTP.csv"
SEED = 42
FEATURES = ["Actual Transaction Arrival Rate", "Block Size", "Orderers"]
TARGETS = ["Avg Latency", "Throughput"]
ORDERERS = [3, 5, 7, 9]
RATES = list(range(10, 201, 5))
BLOCKS = list(range(10, 201, 10))


def models():
    return [
        ("LR", LinearRegression(n_jobs=1)),
        ("BayesianRidge", BayesianRidge()),
        ("Bagging", BaggingRegressor(n_estimators=32, random_state=SEED, n_jobs=1)),
        ("DT", DecisionTreeRegressor(random_state=SEED)),
        ("RF", RandomForestRegressor(n_estimators=64, random_state=SEED, n_jobs=1)),
        (
            "GBR",
            GradientBoostingRegressor(
                n_estimators=120, learning_rate=0.08, max_depth=3, random_state=SEED
            ),
        ),
        (
            "XGB",
            XGBRegressor(
                n_estimators=120,
                learning_rate=0.08,
                max_depth=6,
                n_jobs=1,
                random_state=SEED,
                tree_method="hist",
                objective="reg:squarederror",
            ),
        ),
    ]


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as fp:
        # Filter before using either performance label for any fitting step.
        data = np.array(
            [
                [float(row[k]) for k in FEATURES + TARGETS]
                for row in csv.DictReader(fp)
                if int(row["Orderers"]) in (3, 5, 7)
            ]
        )
    assert data.shape == (18564, 5) and np.all(np.isfinite(data))
    x, y = data[:, :3], data[:, 3:]
    scaler = StandardScaler().fit(x)
    # The symmetric outer product needs only its upper triangle: three squares
    # and three distinct pairwise products in addition to the three z-scores.
    poly = PolynomialFeatures(degree=2, include_bias=False)
    train = poly.fit_transform(scaler.transform(x))
    grid = np.array([[a, b, n] for n in ORDERERS for a in RATES for b in BLOCKS])
    query = poly.transform(scaler.transform(grid))
    predictions = np.empty((len(grid), 7, 2), dtype=np.float64)
    for target, name in enumerate(TARGETS):
        for j, (label, estimator) in enumerate(models()):
            estimator.fit(train, y[:, target])
            col = predictions[:, j, target]
            col[:] = estimator.predict(query)
            print(f"{name} {label}: range {col.min():.6g}–{col.max():.6g}", flush=True)
    assert np.isfinite(predictions).all()
    predictions = predictions.reshape(len(ORDERERS), len(RATES), len(BLOCKS), 7, 2)
    assert predictions.shape == (4, 39, 20, 7, 2)
    np.save(BASE / "perf.npy", predictions, allow_pickle=False)
    params = {
        "source": "https://github.com/JiShuWang/LearningChain/blob/5086d6a5635bd3d3e05de73b7ab3cfc9a69a020d/BlockchainPerformancePrediction/data/HFBTP.csv",
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "training_counts": {str(n): int(np.sum(x[:, 2] == n)) for n in ORDERERS},
        "inputs": FEATURES,
        "zscore_mean": scaler.mean_.tolist(),
        "zscore_std": scaler.scale_.tolist(),
        "columns": poly.get_feature_names_out(["rate", "block", "orderers"]).tolist(),
        "protocol": "Each model fits each metric separately, in original units. All sizes and actual rates for 3, 5, 7 orderers are included. No tuning or label from 9 orderers. Predictions are raw and not clipped.",
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "seed": SEED,
        "threads": 1,
        "model_settings": {
            name: {
                "class": type(est).__name__,
                "parameters": est.get_params(deep=False),
            }
            for name, est in models()
        },
        "axes": [
            ORDERERS,
            RATES,
            BLOCKS,
            [name for name, _ in models()],
            ["Avg Latency (s)", "Throughput (TPS)"],
        ],
        "shape": list(predictions.shape),
        "dtype": str(predictions.dtype),
        "output_sha256": hashlib.sha256((BASE / "perf.npy").read_bytes()).hexdigest(),
    }
    (BASE / "performance_params.json").write_text(
        json.dumps(params, indent=2, default=str) + "\n"
    )
    print(params["versions"], params["training_counts"], params["shape"])


if __name__ == "__main__":
    main()
