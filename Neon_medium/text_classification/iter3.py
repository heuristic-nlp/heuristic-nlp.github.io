#!/usr/bin/env python3
"""Iter 3 (Text Classification): Multi-View (Word1-3+Neg, Char3-6, NB-Weighted) + Internal-Dev Stacked Closed-form Ridge."""
import re, sys, time
import numpy as np
from scipy.sparse import hstack, csr_matrix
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

def surface_feats(texts):
    F = np.zeros((len(texts), 8), dtype=np.float32)
    for i, s in enumerate(texts):
        n = max(len(s), 1)
        F[i, 0] = np.log1p(n) / 10.0
        F[i, 1] = s.count("!") / 5.0
        F[i, 2] = s.count("?") / 5.0
        F[i, 3] = sum(1 for c in s if c.isupper()) / n
        F[i, 4] = sum(1 for c in s if c.isdigit()) / n
        F[i, 5] = float('"' in s)
        F[i, 6] = len(s.split()) / 100.0
        F[i, 7] = float(bool(NEG_RE.search(s)))
    return csr_matrix(F)

def fit_nb_ridge(X_tr, y_tr, X_te, n_cls, alpha):
    scores = np.zeros((X_te.shape[0], n_cls), dtype=np.float64)
    for c in range(n_cls):
        p = np.asarray(X_tr[y_tr == c].sum(axis=0)).ravel() + 1.0
        q = np.asarray(X_tr[y_tr != c].sum(axis=0)).ravel() + 1.0
        r = np.log((p / p.sum()) / (q / q.sum()))
        Xc_tr = normalize(X_tr.multiply(r), norm="l2")
        Xc_te = normalize(X_te.multiply(r), norm="l2")
        yc = np.where(y_tr == c, 1.0, -1.0).astype(np.float32)
        clf = Ridge(alpha=alpha, solver="lsqr", tol=1e-3)
        clf.fit(Xc_tr, yc)
        scores[:, c] = clf.predict(Xc_te)
    return scores

def fit_std_ridge(X_tr, y_tr, X_te, n_cls, alpha):
    Y = np.full((len(y_tr), n_cls), -1.0, dtype=np.float32)
    Y[np.arange(len(y_tr)), y_tr] = 1.0
    clf = Ridge(alpha=alpha, solver="lsqr", tol=1e-3)
    clf.fit(X_tr, Y)
    return clf.predict(X_te)

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("text_classification", name)
    text_key = "sentence" if name == "sst2" else "text"
    raw_tr = [r[text_key] for r in train_rows]
    raw_ev = [r[text_key] for r in eval_rows]
    tr_y = np.array([int(r["label"]) for r in train_rows])
    ev_y = np.array([int(r["label"]) for r in eval_rows])
    n_cls = int(tr_y.max()) + 1

    # Strict 90/10 internal dev split from train_rows for alpha & view-stacking weights
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(raw_tr))
    n_dev = min(max(int(0.10 * len(raw_tr)), 500), 6000)
    dev_idx, sub_idx = perm[:n_dev], perm[n_dev:]

    tr_neg = [add_negation_scope(s) for s in raw_tr]
    ev_neg = [add_negation_scope(s) for s in raw_ev]

    # Fit vectorizers ONLY on train
    w_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=300000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), min_df=3, max_features=250000, sublinear_tf=True)
    Xw_tr = w_vec.fit_transform(tr_neg)
    Xw_ev = w_vec.transform(ev_neg)
    Xc_tr = c_vec.fit_transform(raw_tr)
    Xc_ev = c_vec.transform(raw_ev)
    Xs_tr = surface_feats(raw_tr)
    Xs_ev = surface_feats(raw_ev)

    Xall_tr = normalize(hstack([Xw_tr, Xc_tr, Xs_tr * 0.2]).tocsr(), norm="l2")
    Xall_ev = normalize(hstack([Xw_ev, Xc_ev, Xs_ev * 0.2]).tocsr(), norm="l2")

    # Select best alpha on internal dev
    best_alpha, best_dev_acc = 1.0, -1.0
    for a in (0.5, 1.5, 3.0):
        sc = fit_std_ridge(Xall_tr[sub_idx], tr_y[sub_idx], Xall_tr[dev_idx], n_cls, a)
        acc = float((sc.argmax(axis=1) == tr_y[dev_idx]).mean())
        if acc > best_dev_acc:
            best_dev_acc = acc
            best_alpha = a

    # Fit 3 diverse views on sub_idx -> dev_idx for closed-form stacking
    d1 = fit_std_ridge(Xall_tr[sub_idx], tr_y[sub_idx], Xall_tr[dev_idx], n_cls, best_alpha)
    d2 = fit_nb_ridge(Xw_tr[sub_idx], tr_y[sub_idx], Xw_tr[dev_idx], n_cls, best_alpha * 1.5)
    d3 = fit_nb_ridge(Xc_tr[sub_idx], tr_y[sub_idx], Xc_tr[dev_idx], n_cls, best_alpha * 1.5)
    Z_dev = np.hstack([d1, d2, d3])
    Y_dev = np.full((len(dev_idx), n_cls), -1.0, dtype=np.float32)
    Y_dev[np.arange(len(dev_idx)), tr_y[dev_idx]] = 1.0
    stacker = Ridge(alpha=10.0, solver="cholesky")
    stacker.fit(Z_dev, Y_dev)

    # Retrain all 3 views on 100% of train_rows and predict on eval_rows
    e1 = fit_std_ridge(Xall_tr, tr_y, Xall_ev, n_cls, best_alpha)
    e2 = fit_nb_ridge(Xw_tr, tr_y, Xw_ev, n_cls, best_alpha * 1.5)
    e3 = fit_nb_ridge(Xc_tr, tr_y, Xc_ev, n_cls, best_alpha * 1.5)
    Z_ev = np.hstack([e1, e2, e3])
    final_scores = stacker.predict(Z_ev)
    preds = final_scores.argmax(axis=1)

    metrics = evaluate_cls(ev_y, preds, name)
    save_hl_result(3, "text_classification", name, "3-View (Word1-3+Neg, Char3-6, NB-Weighted) + Internal-Dev Stacked Ridge", eval_split, len(raw_tr), len(raw_ev), metrics, time.time() - t0, notes=f"dev_alpha={best_alpha}, dev_acc={best_dev_acc:.4f}")

if __name__ == "__main__":
    for ds in ["ag_news", "imdb", "sst2"]:
        run_dataset(ds)
