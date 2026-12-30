"""Iteration 3 - text classification: NB smoothing tuned on a 10% internal dev split carved from train."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from sklearn.metrics import accuracy_score

from common import MultinomialNB, load_split, run_datasets, split_dev
from iter1 import CAT, SPECS, FIELD, prep, n_classes
from iter2 import make_vec

ALPHAS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]


def run_dataset(ds, split):
    f = FIELD[ds]
    K = n_classes(ds)
    full = load_split(CAT, ds, "train")
    tr, dev = split_dev(full, frac=0.1, seed=0)
    ev = load_split(CAT, ds, split)
    ytr = np.array([r["label"] for r in tr])
    ydev = np.array([r["label"] for r in dev])
    yev = np.array([r["label"] for r in ev])

    vec = make_vec()
    Xtr = vec.fit_transform([prep(r[f]) for r in tr])
    Xdev = vec.transform([prep(r[f]) for r in dev])
    best = None
    for a in ALPHAS:
        acc = accuracy_score(ydev, MultinomialNB(alpha=a).fit(Xtr, ytr, K).predict(Xdev))
        if best is None or acc > best[0]:
            best = (acc, a)
    chosen = best[1]

    # Final model: same features, chosen alpha, fit on the 90% train portion only; eval touched once.
    nb = MultinomialNB(alpha=chosen).fit(Xtr, ytr, K)
    pred = nb.predict(vec.transform([prep(r[f]) for r in ev]))
    return {
        "method": (f"Binary unigram+bigram features (min_df=2) + multinomial NB; alpha={chosen} "
                   f"selected on 10% internal train dev (dev acc={best[0]:.4f})"),
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": {"accuracy": accuracy_score(yev, pred)},
    }


def main():
    run_datasets(3, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
