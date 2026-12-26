"""Archive public Xatu parquet files. One day of history precedes March."""

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
START = dt.date(2025, 3, 1)


def download(dest, jobs):
    dest.mkdir(exist_ok=True, parents=True)
    manifest = BASE / "sources.csv"
    pins = {}
    if manifest.exists():
        with manifest.open() as f:
            pins = {r["date"]: r["sha256"] for r in csv.DictReader(f)}

    def fetch(day):
        url = f"https://data.ethpandaops.io/xatu/mainnet/databases/default/mempool_transaction/{day.year}/{day.month}/{day.day}.parquet"
        path = dest / f"{day}.parquet"
        if not path.exists():
            part = path.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--continue-at",
                    "-",
                    "--max-time",
                    "1200",
                    "--retry",
                    "4",
                    "--retry-all-errors",
                    url,
                    "-o",
                    str(part),
                ],
                check=True,
            )
            part.replace(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if pins and digest != pins[str(day)]:
            raise ValueError(f"File differs from pinned version: {day}")
        print(day, path.stat().st_size, flush=True)
        return day, url, path.stat().st_size, digest

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        rows = list(
            pool.map(fetch, [START + dt.timedelta(days=i) for i in range(-1, 31)])
        )
    if not pins:
        with manifest.open("x", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["date", "url", "bytes", "sha256"])
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    opt = p.parse_args()
    download(opt.destination, opt.jobs)
