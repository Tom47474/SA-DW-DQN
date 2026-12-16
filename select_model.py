import csv, json
import numpy as np
from pathlib import Path
from simulator import SEEDS
from sa_dw_dqn import CANDIDATES, TRIALS, CFG


def scan():
    vals = []
    for m in CANDIDATES:
        if not Path(f"fit/{m}_151.json").exists():
            continue
        a = [json.load(open(f"fit/{m}_{s}.json"))["scan"] for s in SEEDS]
        for alp in a[0]:
            if float(alp) == 0:
                continue
            v = np.array([i[alp] for i in a])
            vals.append([m, alp, *v.mean(0), v[:, -1].std(ddof=1)])
    return sorted(vals, key=lambda x: -x[-2])


if __name__ == "__main__":
    rows = scan()
    assert len(rows) == 4 * 32
    with open("validation.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow("model alpha natL natT natJ mixL mixT mixJ J sdJ".split())
        w.writerows(rows)
    m, alpha = rows[0][:2]
    p = max(csv.DictReader(open("mpc_scan.csv")), key=lambda r: float(r["J"]))
    params = [float(p[s]) for s in ("blend", "spread", "omega", "gamma")] + [
        int(p["depth"])
    ]
    info = dict(
        model=m,
        alpha=float(alpha),
        settings=TRIALS.get(m, CFG.get(m)),
        score=rows[0][-2],
        mpc=params,
        mpc_score=float(p["J"]),
    )
    print(info)
    Path("selection_result.json").write_text(json.dumps(info, indent=2))
