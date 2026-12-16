"""Run the offline benchmark from the repository root, one stage or all at once."""

import argparse
from pathlib import Path
import subprocess
import sys

STAGES = {
    "prepare": ["fetch_data.py", "performance.py", "forecast.py", "simulator.py"],
    "train": ["train.py", "augmented.py", "sa_dw_dqn.py main", "sa_dw_dqn.py ablate"],
    "evaluate": ["evaluate.py", "sensitivity.py", "independent_check.py"],
    "report": ["report.py", "main_table.py", "figures.py"],
    "transfer": ["transfer.py select", "transfer.py target", "secondary.py"],
    "search": ["sa_dw_dqn.py search", "mpc.py", "select_model.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", *STAGES])
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    options = parser.parse_args()
    stages = (
        ["prepare", "train", "evaluate", "report", "transfer"]
        if options.stage == "all"
        else [options.stage]
    )
    for stage in stages:
        for cmd in STAGES[stage]:
            print(f"[{stage}] python {cmd}", flush=True)
            if not options.dry_run:
                subprocess.run(
                    [sys.executable, *cmd.split()],
                    cwd=Path(__file__).resolve().parent,
                    check=True,
                )


if __name__ == "__main__":
    main()
