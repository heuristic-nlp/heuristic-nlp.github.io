"""Iteration 3 - extractive QA: span-length bias, max span length and (SQuAD v2) null threshold tuned on a
held-out internal dev split carved from train; token NB fit on the remaining train portion only."""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

from common import load_split, run_datasets, split_dev
from iter1 import CAT, SPECS, evaluate_qa
from iter2 import TRAIN_CAP, train_nb, prepare, decode

B_GRID = [-1.0, -0.5, 0.0, 0.5, 1.0]
ML_GRID = [5, 8, 12, 16]
DEV_N = 1500


def run_dataset(ds, split):
    full = load_split(CAT, ds, "train")
    tr, dev = split_dev(full, frac=0.1, seed=0, n=min(DEV_N, max(1, len(full) // 10)))
    sub = random.Random(0).sample(tr, min(TRAIN_CAP, len(tr)))
    W = train_nb(sub)

    dev_items = [(r, prepare(r, W)) for r in dev]
    has_null = ds == "squad_v2"
    best = None
    for b in B_GRID:
        for ml in ML_GRID:
            outs = [decode(it, r["context"], b, ml) for r, it in dev_items]
            scores = np.array([o[1] for o in outs])
            thrs = [-1e9]
            if has_null:
                thrs += list(np.unique(np.quantile(scores, np.linspace(0.05, 0.6, 12))))
            for thr in thrs:
                preds = [o[0] if o[1] >= thr else "" for o in outs]
                f1 = evaluate_qa(dev, preds)["f1"]
                if best is None or f1 > best[0]:
                    best = (f1, b, ml, thr)
    _, b, ml, thr = best

    ev = load_split(CAT, ds, split)
    preds = []
    for r in ev:
        text, score = decode(prepare(r, W), r["context"], b, ml)
        preds.append(text if score >= thr else "")
    null_note = f", null threshold={thr:.3f}" if has_null else ", no null prediction"
    return {
        "method": (f"Token NB + span search; span bias b={b}, max length={ml}{null_note}; "
                   f"hyperparameters selected on {len(dev)} internal train dev examples (dev F1={best[0]:.4f})"),
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": evaluate_qa(ev, preds),
    }


def main():
    run_datasets(3, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
