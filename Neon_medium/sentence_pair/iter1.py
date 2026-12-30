#!/usr/bin/env python3
"""Iter 1 (Sentence Pair): Concat TF-IDF + Basic Lexical Overlap + Closed-form Ridge (No NN, No GD)."""
import re, sys, time
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_cls, save_hl_result

TOKEN_RE = re.compile(r"[a-z0-9]+")

def overlap_feats(a_list, b_list):
    feats = np.zeros((len(a_list), 8), dtype=np.float32)
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        ta = TOKEN_RE.findall(a.lower())
        tb = TOKEN_RE.findall(b.lower())
        sa, sb = set(ta), set(tb)
        inter = len(sa & sb)
        union = max(len(sa | sb), 1)
        la, lb = max(len(ta), 1), max(len(tb), 1)
        feats[i, 0] = inter / union
        feats[i, 1] = inter / la
        feats[i, 2] = inter / lb
        feats[i, 3] = abs(la - lb) / max(la, lb)
        feats[i, 4] = lb / la
        feats[i, 5] = len(sa - sb) / la
        feats[i, 6] = len(sb - sa) / lb
        feats[i, 7] = len(a) / max(len(b), 1)
    return csr_matrix(feats)

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("sentence_pair", name)
    k1, k2 = ("premise", "hypothesis") if name == "snli" else ("sentence1", "sentence2")
    tr_a, tr_b = [r[k1] for r in train_rows], [r[k2] for r in train_rows]
    ev_a, ev_b = [r[k1] for r in eval_rows], [r[k2] for r in eval_rows]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True)
    vec.fit(tr_a + tr_b)
    Xa_tr, Xb_tr = vec.transform(tr_a), vec.transform(tr_b)
    Xa_ev, Xb_ev = vec.transform(ev_a), vec.transform(ev_b)

    cos_tr = csr_matrix(np.asarray(Xa_tr.multiply(Xb_tr).sum(axis=1)))
    cos_ev = csr_matrix(np.asarray(Xa_ev.multiply(Xb_ev).sum(axis=1)))

    X_tr = hstack([Xa_tr, Xb_tr, overlap_feats(tr_a, tr_b), cos_tr]).tocsr()
    X_ev = hstack([Xa_ev, Xb_ev, overlap_feats(ev_a, ev_b), cos_ev]).tocsr()

    if name == "stsb":
        tr_y = np.array([float(r["label"]) for r in train_rows], dtype=np.float32)
        ev_y = np.array([float(r["label"]) for r in eval_rows], dtype=np.float32)
        clf = Ridge(alpha=5.0, solver="lsqr", tol=1e-4)
        clf.fit(X_tr, tr_y)
        preds = np.clip(clf.predict(X_ev), 0.0, 5.0)
    else:
        tr_y = np.array([int(r["label"]) for r in train_rows])
        ev_y = np.array([int(r["label"]) for r in eval_rows])
        n_cls = int(tr_y.max()) + 1
        Y_tr = np.zeros((len(tr_y), n_cls), dtype=np.float32)
        Y_tr[np.arange(len(tr_y)), tr_y] = 1.0
        clf = Ridge(alpha=2.0, solver="lsqr", tol=1e-4)
        clf.fit(X_tr, Y_tr)
        preds = clf.predict(X_ev).argmax(axis=1)

    metrics = evaluate_cls(ev_y, preds, name)
    save_hl_result(1, "sentence_pair", name, "Concat TF-IDF + Overlap/Cosine + Ridge", eval_split, len(tr_a), len(ev_a), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["mrpc", "stsb", "snli"]:
        run_dataset(ds)
