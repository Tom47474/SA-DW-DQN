"""Turn a complete Gateway run into measured-only tables. No projection fallback."""

import argparse, csv, hashlib, json
from pathlib import Path
from statistics import fmean
from collections import defaultdict


def export(folder):
    schedule = Path(__file__).with_name("schedule.csv")
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        not (folder / "COMPLETE").exists()
        or hashlib.sha256(schedule.read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("Unfinished run or mismatched schedule")
    with schedule.open() as src:
        plan = {
            (x["dataset"], x["method"], x["window"]): x for x in csv.DictReader(src)
        }
    groups = defaultdict(list)
    with (folder / "windows.jsonl").open() as src:
        for line in src:
            r = json.loads(line)
            key = (r["dataset"], r["method"], r["window"])
            if r["source"] != "FABRIC_GATEWAY" or any(
                r[k] != v for k, v in plan[key].items()
            ):
                raise ValueError("Expected Gateway records for this schedule only")
            raw = folder / r["log"]
            if not raw.is_file() or raw.parent.resolve() != folder.resolve():
                raise ValueError("Missing local transaction log")
            with raw.open() as f:
                ok = [a for a in map(json.loads, f) if a["outcome"] == "VALID"]
            if (
                len(ok) != r["valid"]
                or not ok
                or r["planned"]
                != r["valid"] + r["unconfirmed"] + r["invalid"] + r["dropped"]
            ):
                raise ValueError("Incomplete transaction counts")
            r["latency_s"] = fmean(a["latency_ms"] / 1000 for a in ok)
            r["tps"] = sum(a["commit_ms"] <= 300000 for a in ok) / 300.0
            groups[key[:2]].append(r)
    rows = []
    if not groups:
        raise ValueError("No data")
    for (dataset, method), group in sorted(groups.items()):
        expected = sorted(
            (rep, j) for rep in range(1, 1 + meta["repeat"]) for j in range(1, 13)
        )
        if sorted((r["rep"], int(r["window"])) for r in group) != expected:
            raise ValueError("Missing or repeated window")
        avg = lambda k: fmean(r[k] for r in group)
        total = lambda k: sum(r[k] for r in group)
        latency = avg("latency_s")
        tps = avg("tps")
        rows.append(
            [
                "FABRIC_GATEWAY",
                dataset,
                method,
                latency,
                tps,
                (tps / 200.0 - latency) * 0.5,
                total("planned"),
                total("valid"),
                total("invalid"),
                total("unconfirmed"),
                total("dropped"),
                total("change_s"),
                total("valid") / (total("elapsed_s") + total("change_s")),
            ]
        )
    with (folder / "measured.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "evidence,dataset,method,latency_s,tps,J,planned,valid,invalid,unconfirmed,dropped,config_change_s,valid_per_active_drain_change_s".split(
                ","
            )
        )
        w.writerows(rows)
    print("Wrote", folder / "measured.csv")
    if any(row[8] + row[9] + row[10] for row in rows):
        print("Check invalid, unconfirmed and dropped counts before interpretation.")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    export(p.parse_args().directory)
