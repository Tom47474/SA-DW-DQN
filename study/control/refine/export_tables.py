"""Generate the numerical tables and figure data from unrounded records."""

import csv
import json
from statistics import mean

from report import DATA, ETA, METHOD, RESULT, out, save


def rows(name):
    with (RESULT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def export():
    s = {(r["dataset"], r["method"]): r for r in rows("summary")}
    p = {(r["dataset"], r["method"]): r for r in rows("paired")}
    med = {(r["dataset"], r["method"]): r for r in rows("median_paired")}
    ctl = [
        METHOD,
        "AllDDQN",
        "AllMINTO",
        "AllZero",
        "Plan",
        "EqualWeight",
        "NoScene",
        "NoForecast",
        "NoDiff",
        "EqualMix",
        "Interp",
        "CoopPlan",
        "NoProjection",
        "NoGuard",
    ]
    save(
        "table_4_6_b",
        "method,J,dJ,low,high",
        [
            [
                m,
                s["NewPaths", m]["J"],
                *[
                    p["NewPaths", m][k] if m != METHOD else ""
                    for k in ("dJ", "low", "high")
                ],
            ]
            for m in ctl
        ],
    )
    save(
        "table_4_7_b",
        "eta,L,TPS,J,J9",
        [
            [
                k / 100,
                *[s["NewPaths", m][j] for j in ("L", "TPS", "J")],
                s["Order9", m]["J"],
            ]
            for k, m in ETA.items()
        ],
    )
    a = rows("perturb")
    save(
        "table_4_8_b",
        "kind,level," + ",".join(DATA),
        [
            [
                t,
                x,
                *[
                    mean(
                        float(r["J"])
                        for r in a
                        if r["dataset"] == ds
                        and r["kind"] == t
                        and float(r["level"]) == x
                    )
                    for ds in DATA
                ],
            ]
            for t, x in [
                ("noise", 0),
                ("noise", 0.05),
                ("noise", 0.1),
                ("noise", 0.2),
                ("noise", 0.3),
                ("bias", -0.1),
                ("bias", 0.1),
                ("lag", 3),
            ]
        ],
    )
    results = []
    for ds in ["NewPaths", "Order9", "Confirm", "Confirm9"]:
        for mode in ["mean", "median"] if ds.endswith("9") else ["known"]:
            pair = (med if mode == "median" else p)[ds, "MPC"]
            a = s[ds, METHOD]["J"]
            b = (
                next(
                    r["J"]
                    for r in rows("median")
                    if r["dataset"] == ds and r["method"] == "MPC"
                )
                if mode == "median"
                else s[ds, "MPC"]["J"]
            )
            results.append(
                [ds, mode, a, b, *[pair[k] for k in ["dJ", "wins", "low", "high"]]]
            )
    save(
        "table_4_9_b", "dataset,MPC_calibration,SA-DW-DQN,MPC,dJ,wins,low,high", results
    )
    with (out / "validation.csv").open() as f:
        header, *log = csv.reader(f)
    log = [r for r in log if r[0] not in [*ETA.values(), *ctl]]
    for f in sorted((RESULT / "fit").glob("*.json")):
        method, seed = f.stem.rsplit("_", 1)
        rec = json.loads(f.read_text())
        log.extend(
            [method, seed, r[0], r[3], r[6], r[7], int(rec["step"] == r[0])]
            for r in rec["checks"]
        )
    save("curves", ",".join(header), log)


if __name__ == "__main__":
    export()
