from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
import csv
import numpy as np

C = ["#005F68", "#C55525", "#314B75", "#717B83"]
for font in [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]:
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        fname = font_manager.FontProperties(fname=font).get_name()
        if "Hiragino" in fname:
            break
if "fname" not in globals():
    fname = "Noto Sans CJK SC"
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", fname],
        "font.size": 9.2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#97A4AA",
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "text.color": "#152936",
        "axes.labelcolor": "#152936",
        "xtick.color": "#314856",
        "ytick.color": "#314856",
        "lines.linewidth": 1.6,
    }
)


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def col(rows, name, key):
    return np.array(
        [float(a[key]) for a in rows if a.get("model", a.get("method")) == name]
    )


def axes(ax):
    ax.grid(axis="y", lw=0.6, color="#d7dfe2")


def save(n):
    plt.savefig(
        "plots/" + n + ".png",
        dpi=330,
        bbox_inches="tight",
        pad_inches=0.045,
        facecolor="white",
    )
    plt.savefig(
        "plots/" + n + ".pdf", bbox_inches="tight", pad_inches=0.045, facecolor="white"
    )
    plt.close()


Path("plots").mkdir(exist_ok=True)


def paths():
    data = read("path_results.csv")
    delta = (
        col([x for x in data if x["suite"] == "fresh"], "SA-DW-DQN", "J")
        - col([x for x in data if x["suite"] == "fresh"], "MPC", "J")
    ).reshape(4, 24) * 1000
    fig, ax = plt.subplots(figsize=(6.45, 2.20))
    ax.axhline(0, c="#374E59", lw=0.85)
    for i, (v, k) in enumerate(zip(delta, ["阶跃", "周期", "脉冲", "随机切换"])):
        pos = np.arange(24) + i * 28
        y = np.sort(v)
        ax.scatter(
            pos,
            y,
            s=11,
            marker="o",
            edgecolor="none",
            c=np.where(y >= 0, C[0], C[1]),
            zorder=5,
        )
        ax.hlines(y.mean(), pos.min() - 1, pos.max() + 1, color=C[2], lw=1.4)
    ax.set_xticks(
        np.arange(4) * 28 + 11.5,
        [
            g + "  (" + str((v > 0).sum()) + "/24)"
            for v, g in zip(delta, ["阶跃", "周期", "短脉冲", "随机切换"])
        ],
    )
    ax.set_ylabel("相对 MPC 的 ΔJ  (×10⁻³)")
    axes(ax)
    ax.set_xlim(-3, 110)
    print("path wins", (delta > 0).sum(1), delta.min(), delta.max())
    save("paths")


def ablation():
    data = {x["comparator"]: x for x in read("paired.csv") if x["suite"] == "fresh"}
    items = [
        ("Prior", "仅保留规划"),
        ("NoDiff", "去掉动作差分损失"),
        ("NoPrior", "去掉规划先验"),
        ("NoTrend", "取消趋势校正方案"),
        ("NoScene", "屏蔽网络场景输入"),
        ("OneStep", "单步学习目标"),
        ("EqualWeight", "固定等权"),
        ("NoForecast", "移除 CFAD 预测"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.54))
    for i, (m, l) in enumerate(items):
        a, b, c = [float(data[m][k]) * 1000 for k in ["loJ", "dJ", "hiJ"]]
        ax.errorbar(
            b,
            i,
            xerr=[[b - a], [c - b]],
            color=C[0] if a > 0 else C[3],
            fmt="o",
            capthick=0.9,
            capsize=3,
            lw=1.6,
            ms=4,
        )
    ax.set_yticks(range(len(items)), [x[1] for x in items])
    ax.invert_yaxis()
    ax.axvline(0, c="#364D58", lw=0.9)
    ax.set_xlabel("完整版减去对应变体的 ΔJ  (×10⁻³)")
    ax.grid(axis="x", lw=0.6, color="#d7dfe2")
    save("intervals")


def bins():
    folder = Path("results/fresh")
    f = np.load(folder / "Cases.npz")
    load = f["load"]
    idx = f["cases"][1]
    means = []
    fig, axs = plt.subplots(1, 3, figsize=(6.45, 2.18), sharey=True)
    for name, label, c in zip(
        ["DDQN", "AugDDQN", "MPC", "SA-DW-DQN"],
        ["DDQN", "增强 DDQN", "MPC", "SA-DW-DQN"],
        [C[3], C[2], C[1], C[0]],
    ):
        act = (np.load(folder / (name + ".npz"))["act"].mean(0) + 1) * 10
        for i, ax in enumerate(axs):

            def avg(lo):
                keep = (
                    (load[:, :-1] >= lo)
                    & (load[:, :-1] < lo + 20 + (lo == 180))
                    & (idx[:, None] == i)
                )
                return act[:, 1:][keep].mean()

            yy = [avg(lo) for lo in range(0, 200, 20)]
            means.extend([[name, 2 * i + 3, j * 20, y] for j, y in enumerate(yy)])
            ax.plot(
                np.arange(10, 200, 20),
                yy,
                c=c,
                label=label,
                lw=1.5,
                ls="--" if name in ["DDQN", "MPC"] else "-",
                marker="o" if name == "SA-DW-DQN" else "",
                ms=2.8,
            )
            ax.set_title(str(i * 2 + 3) + " 个排序节点", fontsize=9.8)
            ax.set_xticks([20, 100, 180])
            axes(ax)
    axs[0].set_ylabel("下一窗区块大小 (笔)")
    axs[1].set_xlabel("上一窗到达率 (TPS)")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        bbox_to_anchor=(0.52, -0.14),
        loc="upper center",
        ncol=4,
        frameon=False,
        columnspacing=1.4,
    )
    save("load")
    with open("binned.csv", "w") as out:
        w = csv.writer(out)
        w.writerow("model orderers lowerEdge meanBlock".split())
        w.writerows(means)


if __name__ == "__main__":
    paths()
    ablation()
    bins()
