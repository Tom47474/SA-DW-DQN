"""Independent checks of aggregation, six-step labels, and frozen replay scores."""

import argparse
import csv
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
STUDY = BASE.parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(raw):
    counts = np.loadtxt(
        STUDY / "inputs/Mempool_5min.csv", delimiter=",", skiprows=1, usecols=(3, 4, 5)
    )
    daily = read(BASE / "daily.csv")
    assert len(daily) == 32 and counts.shape == (8928, 3)
    np.testing.assert_allclose(counts[:, 0] / 300, counts[:, 1], atol=5.1e-10, rtol=0)
    np.testing.assert_array_equal(
        counts[:, 0].reshape(31, 288).sum(1),
        [int(r["first_in_period"]) for r in daily[1:]],
    )
    assert counts[:, 2].sum() == 0
    if raw:
        import duckdb

        files = [str(raw / (r["day"] + ".parquet")) for r in daily]
        with duckdb.connect(config={"threads": 3, "memory_limit": "5GB"}) as db:
            # Independent of daily rollups. Compare exact timestamps, grouping on the raw 66-byte keys.
            rows = db.execute(
                """
                SELECT (epoch_ms(first_seen)-1740787200000)//300000 AS idx,count(*)
                FROM (SELECT hash,min(event_date_time) AS first_seen
                      FROM read_parquet(?) GROUP BY hash)
                WHERE epoch_ms(first_seen)>=1740787200000
                GROUP BY idx ORDER BY idx
            """,
                [files],
            ).fetchall()
            np.testing.assert_array_equal(
                np.asarray(rows),
                np.column_stack([np.arange(len(counts)), counts[:, 0]]),
            )
            print("All first-observation bins match raw transaction identities.")
    row = read(BASE / "transfer.csv")[-1]
    assert row["dataset"] == "Mempool"
    with np.load(BASE / "replay.npz", allow_pickle=False) as f:
        v, p = f["inputs"], f["forecasts"]
        np.testing.assert_allclose(
            v,
            (
                15
                + 170
                * np.clip(
                    (counts[-1752:, 1] - float(row["p01"]))
                    / (float(row["p99"]) - float(row["p01"])),
                    0,
                    1,
                )
            ).astype("f"),
        )
        np.testing.assert_allclose(
            [
                np.mean(abs(v[24:] - p[23:-1])) / 170,
                np.mean(abs(v[24:] - v[23:-1])) / 170,
            ],
            [float(row["cfad_mae"]), float(row["persistence_mae"])],
        )
        assert f["sa"].shape == (10, 12, 1728, 4) and f["mpc"].shape == (12, 1728, 4)
        for key in ["sa", "mpc"]:
            trace = f[key]
            assert (abs(np.diff(trace[..., 1], axis=-1)) <= 10).all()
            latency, tps = trace[..., 2:].astype(float).reshape(-1, 2).mean(0)
            np.testing.assert_allclose(
                [latency, tps, 0.5 * (tps / 200 - latency)],
                [float(row[key + "_" + k]) for k in ["latency", "tps", "score"]],
            )
    print("Window counts and both replays verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path)
    check(parser.parse_args().raw)
