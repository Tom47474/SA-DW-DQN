"""Download a fixed public Actions run, check every archive, then verify receipts."""

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def unpack(index, dest):
    with index.open() as f:
        meta = list(csv.DictReader(f))
    require(len(meta) == 24, "missing cases")
    dest.mkdir(parents=True, exist_ok=True)
    for item in meta:
        name = item["name"]
        require(
            re.fullmatch(r"raw-(Reserve|BTCUSDT|Mempool)-[A-Za-z0-9-]+", name), name
        )
        path = dest / (name + ".zip")
        url = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{int(item['id'])}/zip"
        print(name, flush=True)
        for attempt in range(4):
            with path.open("wb") as out:
                rc = subprocess.run(["gh", "api", url], check=False, stdout=out).returncode
            if (
                rc == 0
                and path.stat().st_size == int(item["size_in_bytes"])
                and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
            ):
                break
            time.sleep(3 * (attempt + 1))
        else:
            raise ValueError("artifact digest " + name)
        with ZipFile(path) as z:
            for info in z.infolist():
                require(
                    re.fullmatch(
                        r"[0-9a-f]{32}/(COMPLETE|manifest\.json|measured\.csv|windows\.jsonl|1_[A-Za-z0-9-]+_[A-Za-z0-9-]+_[0-9]+\.jsonl)?",
                        info.filename,
                    ),
                    info.filename,
                )
            z.extractall(dest / name)


def verify(dest):
    count = 0
    for p in sorted(dest.glob("raw-*/*/windows.jsonl")):
        for w in map(json.loads, p.read_text().splitlines()):
            seen = set()
            txs = set()
            counts = {"valid": 0, "invalid": 0, "unconfirmed": 0}
            with (p.parent / w["log"]).open() as f:
                for r in map(json.loads, f):
                    require(
                        r["i"] not in seen and 0 <= r["i"] < w["planned"], "request id"
                    )
                    seen.add(r["i"])
                    require(
                        0 <= r["at_ms"] <= r["commit_ms"]
                        and math.isclose(
                            r["commit_ms"] - r["at_ms"], r["latency_ms"], abs_tol=1e-5
                        ),
                        "time",
                    )
                    if r["outcome"] == "VALID":
                        require(
                            int(r["block"]) > 0
                            and re.fullmatch("[0-9a-f]{64}", r["tx"])
                            and r["tx"] not in txs,
                            "receipt",
                        )
                        txs.add(r["tx"])
                        counts["valid"] += 1
                    elif r["outcome"].startswith("INVALID_"):
                        counts["invalid"] += 1
                    elif r["outcome"].startswith("UNCONFIRMED_"):
                        counts["unconfirmed"] += 1
                    else:
                        raise ValueError("status")
            require(
                len(seen) + w["dropped"] == w["planned"]
                and all(w[k] == v for k, v in counts.items()),
                "counts",
            )
            count += 1
    require(count == 288, count)
    print("Checked receipts for", count, "windows")


if __name__ == "__main__":
    idx, target = map(Path, sys.argv[1:])
    unpack(idx, target)
    verify(target)
