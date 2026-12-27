import json
from pathlib import Path
import csv, hashlib

b = Path(__file__).resolve().parent
r = b.parent.parent
s = b.parent
a = b / "archive"
names = [
    "LearningChain",
    "AdaChain",
    "RLChain",
    "ROBB",
    "MR.Q",
    "BTR",
    "MINTO-DQN",
    "PQN",
    "MeDQN",
    "IQL",
    "XQL",
    "MPC",
]
for label, header in [
    ("scores", ["dataset", "method", "J"]),
    ("components", ["dataset", "method", "L", "TPS"]),
]:
    rows = list(csv.DictReader(open(a / "summary.csv")))
    g = ["Reserve", "BTCUSDT", "Mempool"] + (
        ["NewPaths", "Order9"] if label == "scores" else []
    )
    with open(
        a / f"table_4_5_{'a' if label == 'scores' else 'b'}.csv", "w", newline=""
    ) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method"] + [k + "_" + h for k in g for h in header[2:]])
        for m in names + ["SA-DW-DQN"]:
            w.writerow(
                [m]
                + [
                    next(r[h] for r in rows if r["dataset"] == d and r["method"] == m)
                    for d in g
                    for h in header[2:]
                ]
            )
with open(a / "validation.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        ["method", "seed", "step", "natural_J", "synthetic_J", "mean_J", "selected"]
    )
    for fn in sorted(a.glob("**/fit/*.json")):
        name, seed = fn.stem.rsplit("_", 1)
        if fn.parent.parent != a:
            name = fn.parent.parent.name
        x = json.loads(fn.read_text())
        for z in x["checks"]:
            w.writerow(
                [
                    name,
                    seed,
                    z[0],
                    z[1] if len(z) == 4 else z[3],
                    z[-2],
                    z[-1],
                    int(z[0] == x["step"]),
                ]
            )
with open(b / "SHA256SUMS", "w") as f:
    for path in sorted(
        [
            *a.rglob("*"),
            *(s / "replay/models").glob("*"),
            *(s / "replay/augmodels").glob("*"),
            *(s / "replay/logs").glob("*"),
            *(s / "replay/auglogs").glob("*"),
            *(s / "fabric").glob("*.csv"),
            *(s / "inputs").glob("*_5min.csv"),
        ]
    ):
        if not path.is_file() or path.name.startswith(("NASA", ".")):
            continue
        f.write(
            hashlib.sha256(path.read_bytes()).hexdigest()
            + "  "
            + str(path.relative_to(r))
            + "\n"
        )
