"""Tables 3-8 and 4-10 using frozen weights and Fabric calibration."""

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
STUDY = BASE.parent
ROOT = STUDY.parent
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def run(output):
    import forecast as f
    import sa_dw_dqn as s
    from simulator import surface

    saved = STUDY / "replay"
    f.WEIGHTS = saved / "cfad.pt"
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    details = []
    for name in ("Reserve", "BTCUSDT", "Mempool"):
        a = np.loadtxt(
            STUDY / "inputs" / (name + "_5min.csv"),
            delimiter=",",
            skiprows=1,
            usecols=4,
        )
        lo, hi = np.percentile(a[:5184], [1, 99])
        assert hi > lo
        v = (np.clip((a - lo) / (hi - lo), 0, 1) * 170 + 15)[-1752:].astype("f")
        pred = f.predict(v[None, :])[0].clip(10, 200)
        one = np.mean(abs(v[24:] - pred[23:-1])) / 170
        persistence = np.mean(abs(v[24:] - v[23:-1])) / 170
        env = SimpleNamespace(rate=v, pred=pred, y=surface(v))
        suite = (
            env,
            np.array(
                np.meshgrid([24], [0, 1, 2], [4, 9, 14, 19], indexing="ij")
            ).reshape(3, -1),
            1728,
        )
        ca = s.prepare_policy(suite, s.chosen)
        by_seed = []
        traces = []
        for seed in s.SEEDS:
            net = s.Residual()
            net.load_state_dict(
                torch.load(
                    saved / "fit" / f"{s.chosen}_{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            trace = s.roll(suite, ca, ca[1] + 0.25 * net.eval()(ca[0]).numpy())
            by_seed.append(s.measure(trace))
            details.append([name, seed, *by_seed[-1]])
            traces.append(trace)
        ca = s.prepare(suite, tuple(s.config["mpc"]))
        mpc = s.roll(suite, ca, ca[1])
        if name == "Mempool":
            np.savez_compressed(
                output / "replay.npz",
                inputs=v,
                forecasts=pred,
                sa=np.stack(traces),
                mpc=mpc,
                seeds=s.SEEDS,
            )
        rows.append(
            [name, lo, hi, persistence, one, *np.mean(by_seed, 0), *s.measure(mpc)]
        )
        print(name, *rows[-1][3:])
    for filename, header, data in [
        (
            "transfer.csv",
            "dataset,p01,p99,persistence_mae,cfad_mae,sa_latency,sa_tps,sa_score,mpc_latency,mpc_tps,mpc_score",
            rows,
        ),
        ("control_seeds.csv", "dataset,seed,latency,tps,score", details),
    ]:
        with (output / filename).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split(","))
            w.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=BASE)
    args = parser.parse_args()
    dest = args.output.resolve()
    data = STUDY / "inputs" / "HFBTP.csv"
    if not data.exists():
        data = ROOT / "data" / "HFBTP.csv"
    if not data.exists():
        raise FileNotFoundError("Run python fetch_data.py first.")
    import hashlib

    assert (
        hashlib.sha256(data.read_bytes()).hexdigest()
        == "f70fad156d595310913b7a4a219bd60fddfcd2f26106f16295d114e4aa49f899"
    )
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        Path("data").mkdir()
        Path("data/HFBTP.csv").symlink_to(data)
        Path("config.json").symlink_to(STUDY / "replay/config.json")
        try:
            run(dest)
        finally:
            os.chdir(ROOT)
