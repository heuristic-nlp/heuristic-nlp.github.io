#!/usr/bin/env python3
"""Iter 2 (Text Classification): Negation-scope + Word(1-3) + Char_wb(3-5) TF-IDF + NB Log-Count Ratio + Closed-form Ridge."""
import re, sys, time
import numpy as np
from scipy.sparse import hstack, diags
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_cls, save_hl_result

NEG_RE = re.compile(r"\b(?:not|no|never|neither|nor|nothing|nowhere|hardly|scarcely|barely|cannot|[a-z]+n't)\b", re.I)
WORD_RE = re.compile(r"[a-zA-Z0-9']+")

def add_negation_scope(text):
    toks = WORD_RE.findall(text.lower())
    out = []
    neg_rem = 0
    for t in toks:
        out.append(t)
        if NEG_RE.fullmatch(t):
            neg_rem = 3
        elif neg_rem > 0:
            out.append("NEG_" + t)
            neg_rem -= 1
    return " ".join(out)

def nb_ratio_matrix(X_tr, y_tr, n_cls, alpha=1.0):
    ratios = []
    for c in range(n_cls):
        p = np.asarray(X_tr[y_tr == c].sum(axis=0)).ravel() + alpha
        q = np.asarray(X_tr[y_tr != c].sum(axis=0)).ravel() + alpha
        r = np.log((p / p.sum()) / (q / q.sum()))
        ratios.append(r)
    return ratios

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("text_classification", name)
    text_key = "sentence" if name == "sst2" else "text"
    raw_tr = [r[text_key] for r in train_rows]
    raw_ev = [r[text_key] for r in eval_rows]
    tr_y = np.array([int(r["label"]) for r in train_rows])
    ev_y = np.array([int(r["label"]) for r in eval_rows])

    tr_neg = [add_negation_scope(s) for s in raw_tr]
    ev_neg = [add_negation_scope(s) for s in raw_ev]

    w_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=250000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200000, sublinear_tf=True)

    X_tr = hstack([w_vec.fit_transform(tr_neg), c_vec.fit_transform(raw_tr)]).tocsr()
    X_ev = hstack([w_vec.transform(ev_neg), c_vec.transform(raw_ev)]).tocsr()

    n_cls = int(tr_y.max()) + 1
    ratios = nb_ratio_matrix(X_tr, tr_y, n_cls, alpha=1.0)
    scores = np.zeros((X_ev.shape[0], n_cls), dtype=np.float64)

    for c in range(n_cls):
        D = diags(ratios[c])
        Xc_tr = normalize(X_tr.multiply(ratios[c]), norm=chr(108)+chr(50))
        Xc_ev = normalize(X_ev.multiply(ratios[c]), norm=chr(108)+chr(50))
        yc = np.where(tr_y == c, 1.0, -1.0).astype(np.float32)
        clf = Ridge(alpha=1.5 if name != "sst2" else 2.5, solver="lsqr", tol=1e-3)
        clf.fit(Xc_tr, yc)
        scores[:, c] = clf.predict(Xc_ev)

    preds = scores.argmax(axis=1)
    metrics = evaluate_cls(ev_y, preds, name)
    save_hl_result(2, "text_classification", name, "Negation + Word(1-3)+Char(3-5) TF-IDF + NB-Ratio + Ridge", eval_split, len(raw_tr), len(raw_ev), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["ag_news", "imdb", "sst2"]:
        run_dataset(ds)
