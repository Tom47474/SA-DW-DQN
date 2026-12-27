"""Verify a GitHub Actions evidence directory and produce Table 4-11 as tidy CSV.

Use --raw with the parent of extracted raw-<dataset>-<method> artifacts to
also verify every receipt file and recompute measured.csv via report.py.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from statistics import fmean

from report import export

BASE = Path(__file__).resolve().parent
PLAN = BASE / "schedule.csv"


def check(condition, label):
    if not condition:
        raise ValueError(f"Verification failed: {label}")


def readcsv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(folder, raw=None):
    sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    plan = readcsv(PLAN)
    cases = list(dict.fromkeys((r["dataset"], r["method"]) for r in plan))
    check(len(cases) == 24 and len(plan) == 288, "schedule size")
    seen, outputs, revisions = set(), [], set()
    for ds, m in cases:
        key = f"{ds}-{m}"
        case = folder / ("summary-" + key)
        check(
            (case / "stage.txt").read_text().strip() == "passed (0)"
            and (case / "COMPLETE").read_text().strip() == "complete",
            key,
        )
        meta = json.loads((case / "manifest.json").read_text())
        check(
            meta["sha256"] == sha
            and meta["repeat"] == 1
            and meta["initial"] == 50
            and meta["channel"] == "bench",
            key,
        )
        audit = json.loads((case / "audit.json").read_text())
        run = audit["GITHUB_RUN_ID"] + "-" + audit["GITHUB_RUN_ATTEMPT"]
        check(folder.name == run and len(audit["logs"]) == 12, key)
        revisions.add(audit["GITHUB_SHA"])
        start, end = [
            datetime.strptime(
                (case / (tag + ".txt")).read_text().strip(), "%Y-%m-%dT%H:%M:%SZ"
            )
            for tag in ["start", "end"]
        ]
        check((end - start).total_seconds() >= 3600, key + " timing")
        [row] = readcsv(case / "measured.csv")
        check(
            (row["dataset"], row["method"], row["evidence"])
            == (ds, m, "FABRIC_GATEWAY"),
            key,
        )
        sched = [r for r in plan if (r["dataset"], r["method"]) == (ds, m)]
        windows = list(
            map(json.loads, (case / "windows.jsonl").read_text().splitlines())
        )
        check(len(windows) == 12, key)
        if raw:
            [leaf] = (raw / ("raw-" + key)).glob("*/manifest.json")
            for name in ("manifest.json", "windows.jsonl", "COMPLETE"):
                check(
                    (leaf.parent / name).read_bytes() == (case / name).read_bytes(),
                    name,
                )
        for i, (w, p) in enumerate(zip(windows, sched, strict=True), 1):
            check(
                all(w[k] == v for k, v in p.items())
                and w["rep"] == 1
                and w["source"] == "FABRIC_GATEWAY",
                key,
            )
            check(w["log"] == f"1_{ds}_{m}_{i}.jsonl", key)
            log = audit["logs"][w["log"]]
            check(re.fullmatch("[0-9a-f]{64}", log["sha256"]), key)
            if raw:
                check(
                    hashlib.sha256((leaf.parent / w["log"]).read_bytes()).hexdigest()
                    == log["sha256"],
                    w["log"],
                )
            for event in (log["first"], log["last"]):
                check(
                    event["outcome"] == "VALID"
                    and int(event["block"]) > 0
                    and re.fullmatch("[0-9a-f]{64}", event["tx"])
                    and event["tx"] not in seen,
                    key + " receipts",
                )
                seen.add(event["tx"])
            check(
                w["planned"]
                == int(float(p["rate_tps"]) * 300 + 0.5)
                == sum(w[k] for k in ("valid", "invalid", "dropped", "unconfirmed")),
                key + " counts",
            )
            check(
                w["elapsed_s"] >= 299.99
                and w["latency_s"] > 0
                and 0 <= w["tps"] * 300 <= w["valid"] + 1e-7,
                key + " window",
            )
            check(
                (w["change_s"] > 0) == (w["size"] != w["previous_size"]),
                key + " transition",
            )
        if raw:
            export(leaf.parent)
            check(
                readcsv(leaf.parent / "measured.csv") == [row], key + " recalculation"
            )
        for k in ("latency_s", "tps"):
            check(
                math.isclose(
                    fmean(w[k] for w in windows), float(row[k]), abs_tol=1e-10
                ),
                key + " " + k,
            )
        for k in ("planned", "valid", "invalid", "dropped", "unconfirmed"):
            check(sum(w[k] for w in windows) == int(row[k]), key + " " + k)
        outputs.append(row)
    check(len(revisions) == 1, "multiple code revisions")
    with (folder / "table411.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(outputs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)
    print(
        "Verified 24 cases, 288 windows,",
        len(seen),
        "sample receipts. Source",
        revisions.pop(),
    )
    print(
        {
            k: sum(int(row[k]) for row in outputs)
            for k in ("planned", "valid", "invalid", "unconfirmed", "dropped")
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--raw", type=Path)
    args = ap.parse_args()
    collect(args.directory, args.raw)
