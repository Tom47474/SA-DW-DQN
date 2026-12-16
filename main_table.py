import csv

names = {
    "SA-DW-DQN": "SA-DW-DQN",
    "MPC": "滚动规划 MPC",
    "AugDDQN": "增强 DDQN",
    "Global": "全局评分",
    "Score": "局部评分",
    "Down": "逐步减小",
    "AC": "Actor–Critic",
    "PPO": "PPO",
    "DDQN": "DDQN",
    "RPPO": "循环 PPO",
    "AugPPO": "增强 PPO",
    "AugAC": "增强 Actor–Critic",
    "AugRPPO": "增强循环 PPO",
}
with open("totals.csv", encoding="utf-8-sig") as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if r["suite"] == "fresh" and r["role"] != "diagnostic"
    ]
assert len(rows) == 33
with open("中文主表.csv", "w", encoding="utf-8-sig", newline="") as out:
    w = csv.writer(out)
    w.writerow(
        [
            "排名",
            "方法",
            "模型代号",
            "平均延迟（秒）",
            "平均吞吐量（TPS）",
            "综合评分J",
            "评分的种子间标准差",
            "SA-DW-DQN减去该方法的J",
        ]
    )
    for i, r in enumerate(sorted(rows, key=lambda r: -float(r["J"])), 1):
        m = r["model"]
        w.writerow(
            [
                i,
                names.get(m, "固定 " + m[1:] + " 笔"),
                m,
                *[
                    (round(float(r[z]), 9) or 0.0) if r[z] else ""
                    for z in ["L", "TPS", "J", "sdJ", "diffJ"]
                ],
            ]
        )
