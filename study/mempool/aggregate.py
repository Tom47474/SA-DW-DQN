"""Xatu Ethereum mainnet first observations, UTC, de-duplicated over 32 days."""

import argparse
import csv
import datetime as dt
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from download import BASE, START


def write(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def build(raw, output):
    output.mkdir(exist_ok=True, parents=True)
    with (BASE / "sources.csv").open() as f:
        pins = {r["date"]: r["sha256"] for r in csv.DictReader(f)}
    origin = dt.datetime(2025, 3, 1, tzinfo=dt.timezone.utc)
    first = int(origin.timestamp()) // 60
    raw_minutes = {}
    audit = []
    with (
        TemporaryDirectory() as scratch,
        duckdb.connect(
            config={"threads": 4, "memory_limit": "5GB", "temp_directory": scratch}
        ) as db,
    ):
        for offset in range(-1, 31):
            day = str(START + dt.timedelta(days=offset))
            path = raw / (day + ".parquet")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != pins[day]:
                    raise ValueError("Digest mismatch for " + day)
            # Retain just event timestamps and full 32-byte transaction identities.
            db.execute(
                """CREATE OR REPLACE TEMP TABLE observations AS
                SELECT epoch_ms(event_date_time) // 60000 AS minute,
                       unhex(substr(decode(hash),3)) AS tx
                FROM read_parquet(?)""",
                [str(path)],
            )
            bad = db.execute(
                "SELECT count(*) FROM observations WHERE tx IS NULL OR octet_length(tx)!=32 OR minute IS NULL"
            ).fetchone()[0]
            assert not bad
            minutes = dict(
                db.execute(
                    "SELECT minute,count(*) FROM observations GROUP BY minute"
                ).fetchall()
            )
            assert (
                min(minutes) >= first + offset * 1440
                and max(minutes) < first + (offset + 1) * 1440
            )
            raw_minutes.update(minutes)
            db.execute(
                "CREATE OR REPLACE TEMP TABLE earliest AS SELECT tx, min(minute) AS minute FROM observations GROUP BY tx"
            )
            db.execute(
                "COPY earliest TO ? (FORMAT PARQUET)",
                [str(Path(scratch) / f"{day}.parquet")],
            )
            audit.append(
                [
                    day,
                    sum(minutes.values()),
                    db.execute("SELECT count(*) FROM earliest").fetchone()[0],
                    1440 - len(minutes),
                ]
            )
            print(audit[-1], flush=True)
        db.execute("DROP TABLE observations")
        db.execute("DROP TABLE earliest")
        # Min rather than daily distinct counts also removes repeats across midnight.
        unique = dict(
            db.execute(
                """SELECT minute,count(*) FROM (
               SELECT tx,min(minute) AS minute FROM read_parquet(?) GROUP BY tx
               ) GROUP BY minute""",
                [str(Path(scratch) / "*.parquet")],
            ).fetchall()
        )
    rows = []
    for i in range(31 * 288):
        times = range(first + 5 * i, first + 5 * i + 5)
        missing = sum(m not in raw_minutes for m in times)
        count = sum(unique.get(m, 0) for m in times)
        stamp = (origin + dt.timedelta(minutes=i * 5)).strftime("%Y-%m-%dT%H:%M:%S")
        rows.append([stamp, "UTC", 5, count, f"{count / 300:.9f}", missing])
    for idx, row in enumerate(audit):
        offset = idx - 1
        row.append(
            sum(
                unique.get(m, 0)
                for m in range(first + offset * 1440, first + (offset + 1) * 1440)
            )
        )
    write(
        output / "daily.csv",
        [
            "day",
            "observations",
            "unique_in_day",
            "minutes_without_reports",
            "first_in_period",
        ],
        audit,
    )
    assert sum(r[3] for r in rows) == sum(r[4] for r in audit[1:])
    write(
        output / "Mempool_5min.csv",
        [
            "window_start",
            "time_basis",
            "interval_minutes",
            "count",
            "events_per_second",
            "empty_minutes",
        ],
        rows,
    )
    print(
        "March",
        sum(r[1] for r in audit[1:]),
        sum(r[3] for r in rows),
        "5min windows without reports",
        sum(r[-1] == 5 for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.raw, args.output)
