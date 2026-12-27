"""Check live transaction receipts and three capacity changes outside the timed trial."""

from pathlib import Path
import json
import os
import sys
import tempfile
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import current, set_size, invoke, HERE

size, seq = current()
assert size == 50
records = []
for target in [10, 20, 50]:
    changed, seq = set_size(size, target)
    size = target
    start = perf_counter()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ping.jsonl"
        meta = json.loads(
            invoke("node", HERE / "client.mjs", "probe", "25", p, timeout=90)
        )
        lines = list(map(json.loads, p.read_text().splitlines()))
        ok = [r for r in lines if r["outcome"] == "VALID"]
        assert (
            len(ok) == len(lines) == meta["planned"] == 100 and meta["dropped"] == 0
        ), (meta, len(ok), lines[:1])
        assert len({r["tx"] for r in ok}) == 100 and all(r["block"] for r in ok)
        assert current() == (size, seq)
        records.append(
            dict(
                capacity=size,
                config_sequence=seq,
                seconds=perf_counter() - start,
                valid=len(ok),
                first=ok[0],
                last=ok[-1],
                mean_ms=sum(r["latency_ms"] for r in ok) / len(ok),
            )
        )
        print(records[-1], flush=True)
Path(os.environ["RUNNER_TEMP"], "evidence", "probe.json").write_text(
    json.dumps({"scope": "SMOKE_ONLY", "receipts": records}, indent=2)
)
