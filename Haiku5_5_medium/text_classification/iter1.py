"""Iteration 1 - text classification: unigram counts + multinomial Naive Bayes (train-only)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score

from common import load_meta, load_split, MultinomialNB, run_datasets

CAT = "text_classification"
SPECS = [("ag_news", "test"), ("imdb", "test"), ("sst2", "validation")]
FIELD = {"ag_news": "text", "imdb": "text", "sst2": "sentence"}
TOKEN_PATTERN = r"(?u)\b\w+\b"


def prep(s):
    return s.replace("<br />", " ")


def n_classes(ds):
    return len(load_meta(CAT, ds)["label_schemas"]["label"]["names"])


def run_dataset(ds, split):
    f = FIELD[ds]
    K = n_classes(ds)
    tr = load_split(CAT, ds, "train")
    ev = load_split(CAT, ds, split)
    ytr = np.array([r["label"] for r in tr])
    yev = np.array([r["label"] for r in ev])
    vec = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN)
    Xtr = vec.fit_transform([prep(r[f]) for r in tr])
    nb = MultinomialNB(alpha=1.0).fit(Xtr, ytr, K)
    pred = nb.predict(vec.transform([prep(r[f]) for r in ev]))
    return {
        "method": "Unigram count features + multinomial Naive Bayes (Laplace alpha=1), fit on train only",
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": {"accuracy": accuracy_score(yev, pred)},
    }


def main():
    run_datasets(1, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
