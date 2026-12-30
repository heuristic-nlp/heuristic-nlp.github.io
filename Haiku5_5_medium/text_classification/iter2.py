"""Iteration 2 - text classification: binary unigram+bigram features, NB with min_df=2 and alpha=0.5."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score

from common import MultinomialNB, load_split, run_datasets
from iter1 import CAT, SPECS, FIELD, TOKEN_PATTERN, prep, n_classes


def make_vec():
    return CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN,
                           ngram_range=(1, 2), min_df=2, binary=True)


def run_dataset(ds, split, alpha=0.5):
    f = FIELD[ds]
    K = n_classes(ds)
    tr = load_split(CAT, ds, "train")
    ev = load_split(CAT, ds, split)
    ytr = np.array([r["label"] for r in tr])
    yev = np.array([r["label"] for r in ev])
    vec = make_vec()
    Xtr = vec.fit_transform([prep(r[f]) for r in tr])
    nb = MultinomialNB(alpha=alpha).fit(Xtr, ytr, K)
    pred = nb.predict(vec.transform([prep(r[f]) for r in ev]))
    return {
        "method": "Binary unigram+bigram features (min_df=2) + multinomial NB (alpha=0.5), fit on train only",
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": {"accuracy": accuracy_score(yev, pred)},
    }


def main():
    run_datasets(2, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
