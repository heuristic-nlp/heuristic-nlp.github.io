"""Iteration 3 - sequence labeling: interpolation weights and rare-word threshold tuned on internal train dev."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from common import run_datasets, split_dev
from iter1 import CAT, SPECS, PRIMARY
from iter2 import decode_split, evaluate, get_data

LAMBDA_GRID = [(0.05, 0.25, 0.7), (0.1, 0.3, 0.6), (0.02, 0.18, 0.8), (0.2, 0.3, 0.5)]
MINCOUNT_GRID = [1, 2, 3]


def run_dataset(ds, split):
    full, ev = get_data(ds, split)
    tr, dev = split_dev(full, frac=0.1, seed=0)
    gold_dev = [tags for _, tags in dev]
    best = None
    for lams in LAMBDA_GRID:
        for mc in MINCOUNT_GRID:
            pred = decode_split(ds, tr, dev, lams, mc)
            score = evaluate(ds, gold_dev, pred)[PRIMARY[ds]]
            if best is None or score > best[0]:
                best = (score, lams, mc)
    _, lams, mc = best
    # Final model fit on the 90% train portion with the selected hyperparameters; eval touched once.
    pred = decode_split(ds, tr, ev, lams, mc)
    gold = [tags for _, tags in ev]
    return {
        "method": (f"Trigram HMM, transition lambdas={lams}, rare-word threshold={mc}, "
                   f"selected on 10% internal train dev ({PRIMARY[ds]}={best[0]:.4f})"),
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": evaluate(ds, gold, pred),
    }


def main():
    run_datasets(3, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
