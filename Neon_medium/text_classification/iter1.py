#!/usr/bin/env python3
"""Iter 1 (Text Classification): Word 1-2gram TF-IDF + Closed-form Ridge Regression (No NN, No GD)."""
import sys, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_cls, save_hl_result

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("text_classification", name)
    text_key = "sentence" if name == "sst2" else "text"
    tr_x = [r[text_key] for r in train_rows]
    tr_y = np.array([int(r["label"]) for r in train_rows])
    ev_x = [r[text_key] for r in eval_rows]
    ev_y = np.array([int(r["label"]) for r in eval_rows])

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=120000, sublinear_tf=True)
    X_tr = vec.fit_transform(tr_x)
    X_ev = vec.transform(ev_x)

    n_cls = int(tr_y.max()) + 1
    Y_tr = np.zeros((len(tr_y), n_cls), dtype=np.float32)
    Y_tr[np.arange(len(tr_y)), tr_y] = 1.0

    clf = Ridge(alpha=1.0, solver="lsqr", tol=1e-4)
    clf.fit(X_tr, Y_tr)
    scores = clf.predict(X_ev)
    preds = scores.argmax(axis=1)

    metrics = evaluate_cls(ev_y, preds, name)
    save_hl_result(1, "text_classification", name, "Word(1-2) TF-IDF + Closed-form Ridge", eval_split, len(tr_x), len(ev_x), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["ag_news", "imdb", "sst2"]:
        run_dataset(ds)
