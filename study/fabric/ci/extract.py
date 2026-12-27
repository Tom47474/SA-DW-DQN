"""Preserve verifiable metadata for each 12-window case without credentials."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

folder, out = map(Path, sys.argv[1:])
for name in ("manifest.json", "measured.csv", "windows.jsonl", "COMPLETE"):
    shutil.copyfile(folder / name, out / name)
keys = ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA", "RUNNER_OS", "RUNNER_ARCH", "ImageVersion")
meta = {k: os.getenv(k) for k in keys}
meta["cores"] = os.cpu_count()
meta["cpu"] = next((s.split(":", 1)[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")), "")
meta["logs"] = {}
for line in (folder / "windows.jsonl").read_text().splitlines():
    w = json.loads(line)
    p = folder / w["log"]
    valid = [r for r in map(json.loads, p.read_text().splitlines()) if r["outcome"] == "VALID"]
    assert all(r["block"] and len(r["tx"]) == 64 for r in valid)
    meta["logs"][p.name] = dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                first=valid[0], last=valid[-1])
(out / "audit.json").write_text(json.dumps(meta, indent=2) + "\n")
