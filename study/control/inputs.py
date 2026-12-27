"""Fetch only the two missing CSVs, with pinned source and byte checks."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

S = Path(__file__).resolve().parent.parent
base = "https://raw.githubusercontent.com/JiShuWang/LearningChain/5086d6a5635bd3d3e05de73b7ab3cfc9a69a020d/"
hashes = json.loads((S / "regression/files.json").read_text())["LearningChain"]
for name in ["HFBTP.csv", "BPD1.csv"]:
    key = "BlockchainPerformancePrediction/data/" + name
    p = S / "inputs" / name
    raw = p.read_bytes() if p.exists() else urlopen(base + key, timeout=90).read()
    if hashlib.sha256(raw).hexdigest() != hashes[key]:
        raise ValueError(name)
    if not p.exists():
        p.write_bytes(raw)
    print("verified", name, hashes[key])
