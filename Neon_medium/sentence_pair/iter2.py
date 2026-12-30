#!/usr/bin/env python3
"""Iter 2 (Sentence Pair): Symmetric+Asymmetric TF-IDF (A, B, |A-B|, A*B) + Char/Word Interactions + Negation/Number + Ridge."""
import collections, math, re, sys, time
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_cls, save_hl_result

TOKEN_RE = re.compile(r"[a-z0-9]+")
NUM_RE = re.compile(r"\b\d+(?:[\.,]\d+)?\b")
NEG_WORDS = {"no", "not", "never", "nobody", "none", "nothing", "neither", "nor", "without", "cannot", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont", "cant"}
STOP = {"the","a","an","is","are","was","were","in","on","at","to","of","for","and","or","by","with","as","from","that","this","it","be"}

def lcs_len(a, b):
    if not a or not b: return 0
    if len(a) > 40: a = a[:40]
    if len(b) > 40: b = b[:40]
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else (cur[j - 1] if cur[j - 1] > prev[j] else prev[j])
        prev = cur
    return prev[-1]

def build_idf(texts):
    df = collections.Counter()
    for t in texts:
        for w in set(TOKEN_RE.findall(t.lower())):
            df[w] += 1
    N = max(len(texts), 1)
    return {w: math.log((N + 1) / (c + 1)) + 1.0 for w, c in df.items()}

def rich_pair_feats(a_list, b_list, idf):
    F = np.zeros((len(a_list), 24), dtype=np.float32)
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        al, bl = a.lower(), b.lower()
        ta, tb = TOKEN_RE.findall(al), TOKEN_RE.findall(bl)
        sa, sb = set(ta), set(tb)
        ca = [w for w in ta if w not in STOP]
        cb = [w for w in tb if w not in STOP]
        sca, scb = set(ca), set(cb)

        la, lb = max(len(ta), 1), max(len(tb), 1)
        inter = len(sa & sb)
        union = max(len(sa | sb), 1)
        F[i, 0] = inter / union
        F[i, 1] = inter / max(len(sa), 1)
        F[i, 2] = inter / max(len(sb), 1)
        F[i, 3] = 2 * inter / max(len(sa) + len(sb), 1)

        # Content word overlap
        c_inter = len(sca & scb)
        F[i, 4] = c_inter / max(len(sca | scb), 1)
        F[i, 5] = c_inter / max(len(sca), 1)
        F[i, 6] = c_inter / max(len(scb), 1)

        # IDF-weighted precision/recall/F1
        idf_a = sum(idf.get(w, 2.0) for w in sa) + 1e-6
        idf_b = sum(idf.get(w, 2.0) for w in sb) + 1e-6
        idf_inter = sum(idf.get(w, 2.0) for w in (sa & sb))
        F[i, 7] = idf_inter / idf_a
        F[i, 8] = idf_inter / idf_b
        F[i, 9] = 2 * idf_inter / (idf_a + idf_b)

        # Stem-prefix (first 4 chars) overlap for morphological matching
        pa = {w[:4] for w in sca if len(w) >= 3}
        pb = {w[:4] for w in scb if len(w) >= 3}
        F[i, 10] = len(pa & pb) / max(len(pa | pb), 1)
        F[i, 11] = len(pa & pb) / max(len(pb), 1)

        # Bigram overlap
        ba = set(zip(ta, ta[1:]))
        bb = set(zip(tb, tb[1:]))
        F[i, 12] = len(ba & bb) / max(len(ba | bb), 1)
        F[i, 13] = len(ba & bb) / max(len(bb), 1)

        # LCS ratio
        lc = lcs_len(ta, tb)
        F[i, 14] = lc / la
        F[i, 15] = lc / lb

        # Length features
        F[i, 16] = abs(la - lb) / max(la, lb)
        F[i, 17] = lb / la
        F[i, 18] = len(sb - sa) / max(len(sb), 1)

        # Number matching (huge for MRPC & SNLI)
        na, nb = set(NUM_RE.findall(al)), set(NUM_RE.findall(bl))
        if na or nb:
            F[i, 19] = 1.0 if na == nb else 0.0
            F[i, 20] = 1.0 if (na and nb and na != nb) else 0.0

        # Negation asymmetry (huge for SNLI contradiction)
        nega = any(w in NEG_WORDS or w.endswith("n't") for w in al.split())
        negb = any(w in NEG_WORDS or w.endswith("n't") for w in bl.split())
        F[i, 21] = float(nega)
        F[i, 22] = float(negb)
        F[i, 23] = float(nega != negb)
    return csr_matrix(F)

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("sentence_pair", name)
    k1, k2 = ("premise", "hypothesis") if name == "snli" else ("sentence1", "sentence2")
    tr_a, tr_b = [r[k1] for r in train_rows], [r[k2] for r in train_rows]
    ev_a, ev_b = [r[k1] for r in eval_rows], [r[k2] for r in eval_rows]

    idf = build_idf(tr_a + tr_b)
    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
    w_vec.fit(tr_a + tr_b)
    Xa_tr, Xb_tr = w_vec.transform(tr_a), w_vec.transform(tr_b)
    Xa_ev, Xb_ev = w_vec.transform(ev_a), w_vec.transform(ev_b)

    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100000, sublinear_tf=True)
    c_vec.fit(tr_a + tr_b)
    Ca_tr, Cb_tr = c_vec.transform(tr_a), c_vec.transform(tr_b)
    Ca_ev, Cb_ev = c_vec.transform(ev_a), c_vec.transform(ev_b)

    wcos_tr = csr_matrix(np.asarray(Xa_tr.multiply(Xb_tr).sum(axis=1)))
    wcos_ev = csr_matrix(np.asarray(Xa_ev.multiply(Xb_ev).sum(axis=1)))
    ccos_tr = csr_matrix(np.asarray(Ca_tr.multiply(Cb_tr).sum(axis=1)))
    ccos_ev = csr_matrix(np.asarray(Ca_ev.multiply(Cb_ev).sum(axis=1)))

    # Symmetric & asymmetric sparse interaction: |A - B| and A * B
    diff_tr = abs(Xa_tr - Xb_tr)
    diff_ev = abs(Xa_ev - Xb_ev)
    prod_tr = Xa_tr.multiply(Xb_tr)
    prod_ev = Xa_ev.multiply(Xb_ev)

    F_tr = rich_pair_feats(tr_a, tr_b, idf)
    F_ev = rich_pair_feats(ev_a, ev_b, idf)

    if name == "stsb":
        # For STS-B, symmetric similarity features dominate; keep compact & well-regularized
        X_tr = hstack([F_tr, wcos_tr, ccos_tr, diff_tr * 0.25, prod_tr * 0.5]).tocsr()
        X_ev = hstack([F_ev, wcos_ev, ccos_ev, diff_ev * 0.25, prod_ev * 0.5]).tocsr()
        tr_y = np.array([float(r["label"]) for r in train_rows], dtype=np.float32)
        ev_y = np.array([float(r["label"]) for r in eval_rows], dtype=np.float32)
        clf = Ridge(alpha=10.0, solver="lsqr", tol=1e-4)
        clf.fit(X_tr, tr_y)
        preds = np.clip(clf.predict(X_ev), 0.0, 5.0)
    else:
        X_tr = hstack([Xa_tr, Xb_tr, diff_tr, prod_tr, F_tr * 2.0, wcos_tr * 2.0, ccos_tr * 2.0]).tocsr()
        X_ev = hstack([Xa_ev, Xb_ev, diff_ev, prod_ev, F_ev * 2.0, wcos_ev * 2.0, ccos_ev * 2.0]).tocsr()
        tr_y = np.array([int(r["label"]) for r in train_rows])
        ev_y = np.array([int(r["label"]) for r in eval_rows])
        n_cls = int(tr_y.max()) + 1
        Y_tr = np.zeros((len(tr_y), n_cls), dtype=np.float32)
        Y_tr[np.arange(len(tr_y)), tr_y] = 1.0
        clf = Ridge(alpha=3.0, solver="lsqr", tol=1e-4)
        clf.fit(X_tr, Y_tr)
        preds = clf.predict(X_ev).argmax(axis=1)

    metrics = evaluate_cls(ev_y, preds, name)
    save_hl_result(2, "sentence_pair", name, "TF-IDF(A,B,|A-B|,A*B) + Char/Word/LCS/Neg/Num + Ridge", eval_split, len(tr_a), len(ev_a), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["mrpc", "stsb", "snli"]:
        run_dataset(ds)
