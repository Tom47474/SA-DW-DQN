"""Supplementary control fits use the published replay sampler, loss and checkpoint rule."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "control" / "refine"
sys.path.insert(0, str(REF))
import aligned
from design import SEEDS


def train(variant):
    aligned.FIT = HERE / "trained"
    aligned.FIT.mkdir(exist_ok=True)
    original = aligned.features
    if variant == "NoPrior4":

        def no_prior(*args):
            inputs, q = original(*args)
            return inputs, 0 * q

        aligned.features = no_prior
    elif variant in ("eta16", "eta20"):
        aligned.ETA[int(variant[-2:])] = variant
    else:
        raise ValueError(variant)
    try:
        for seed in SEEDS:
            aligned.train(variant, seed)
    finally:
        aligned.features = original


if __name__ == "__main__":
    for variant in sys.argv[1:] or ["NoPrior4", "eta16", "eta20"]:
        train(variant)
