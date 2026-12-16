import csv
from sa_dw_dqn import prepare, measure, roll
from bench import make_env


def trial():
    suites = [make_env(key) for key in ["valid", "valmix"]]
    with open("mpc_scan.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "blend",
                "spread",
                "omega",
                "gamma",
                "depth",
                "natural_L",
                "natural_T",
                "natural_J",
                "mix_L",
                "mix_T",
                "mix_J",
                "J",
            ]
        )
        for blend in (0.0, 0.25, 0.6):
            for noise in (0.0, 0.5, 1.0, 1.5):
                for gamma, steps in ((0.83, 6), (0.90, 15), (0.99, 20)):
                    cfg = (blend, noise, 0.0, gamma, steps)
                    row = list(cfg)
                    for s in suites:
                        ca = prepare(s, cfg)
                        row.extend(measure(roll(s, ca, ca[1])))
                    row.append(0.5 * (row[-1] + row[-4]))
                    w.writerow(row)


if __name__ == "__main__":
    trial()
