#!/usr/bin/env python3
"""Iter 3 (Sentence Pair): Unmatched Word-Pair Cross-Product + Poly2 Similarity Expansion + Multi-Scale Char/Word TF-IDF + Dev-Tuned Ridge."""
import collections, math, re, sys, time
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, normalize

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_cls, save_hl_result

TOKEN_RE = re.compile(r"[a-z0-9]+")
NUM_RE = re.compile(r"\b\d+(?:[\.,]\d+)?\b")
NEG_WORDS = {"no","not","never","nobody","none","nothing","neither","nor","without","cannot","dont","doesnt","didnt","isnt","arent","wasnt","werent","wont","cant"}
STOP = {"the","a","an","is","are","was","were","in","on","at","to","of","for","and","or","by","with","as","from","that","this","it","be"}

def lcs_len(a, b):
    if not a or not b: return 0
    a, b = a[:40], b[:40]
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else (cur[j - 1] if cur[j - 1] > prev[j] else prev[j])
        prev = cur
    return prev[-1]

def char_trigrams(w):
    w = f"#{w}#"
    return {w[i:i+3] for i in range(max(len(w) - 2, 1))}

def soft_align_score(ca, cb, idf):
    if not ca or not cb: return 0.0
    ga = [(w, char_trigrams(w)) for w in ca[:25]]
    gb = [(w, char_trigrams(w)) for w in cb[:25]]
    num, den = 0.0, 0.0
    for wb, sb in gb:
        w_idf = idf.get(wb, 2.0)
        best = 0.0
        for wa, sa in ga:
            if wa == wb:
                best = 1.0
                break
            sim = len(sa & sb) / max(len(sa | sb), 1)
            if sim > best:
                best = sim
        num += w_idf * best
        den += w_idf
    return num / max(den, 1e-6)

def build_idf(texts):
    df = collections.Counter()
    for t in texts:
        for w in set(TOKEN_RE.findall(t.lower())):
            df[w] += 1
    N = max(len(texts), 1)
    return {w: math.log((N + 1) / (c + 1)) + 1.0 for w, c in df.items()}

def extract_dense_and_cross(a_list, b_list, idf, include_cross=True):
    F = np.zeros((len(a_list), 28), dtype=np.float32)
    cross_feats = [] if include_cross else None
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        al, bl = a.lower(), b.lower()
        ta, tb = TOKEN_RE.findall(al), TOKEN_RE.findall(bl)
        sa, sb = set(ta), set(tb)
        ca = [w for w in ta if w not in STOP]
        cb = [w for w in tb if w not in STOP]
        sca, scb = set(ca), set(cb)

        la, lb = max(len(ta), 1), max(len(tb), 1)
        inter = len(sa & sb)
        F[i, 0] = inter / max(len(sa | sb), 1)
        F[i, 1] = inter / max(len(sa), 1)
        F[i, 2] = inter / max(len(sb), 1)
        F[i, 3] = 2 * inter / max(len(sa) + len(sb), 1)

        c_inter = len(sca & scb)
        F[i, 4] = c_inter / max(len(sca | scb), 1)
        F[i, 5] = c_inter / max(len(sca), 1)
        F[i, 6] = c_inter / max(len(scb), 1)

        idf_a = sum(idf.get(w, 2.0) for w in sa) + 1e-6
        idf_b = sum(idf.get(w, 2.0) for w in sb) + 1e-6
        idf_inter = sum(idf.get(w, 2.0) for w in (sa & sb))
        F[i, 7] = idf_inter / idf_a
        F[i, 8] = idf_inter / idf_b
        F[i, 9] = 2 * idf_inter / (idf_a + idf_b)

        # Soft character-trigram alignment (handles morphology/typos/synonyms-roots)
        s_ab = soft_align_score(ca, cb, idf)
        s_ba = soft_align_score(cb, ca, idf)
        F[i, 10] = s_ab
        F[i, 11] = s_ba
        F[i, 12] = 2 * s_ab * s_ba / max(s_ab + s_ba, 1e-6)

        # Bigram & trigram overlap
        ba, bb = set(zip(ta, ta[1:])), set(zip(tb, tb[1:]))
        F[i, 13] = len(ba & bb) / max(len(ba | bb), 1)
        F[i, 14] = len(ba & bb) / max(len(bb), 1)

        lc = lcs_len(ta, tb)
        F[i, 15] = lc / la
        F[i, 16] = lc / lb
        F[i, 17] = abs(la - lb) / max(la, lb)
        F[i, 18] = lb / la
        F[i, 19] = len(sb - sa) / max(len(sb), 1)
        F[i, 20] = len(sa - sb) / max(len(sa), 1)

        # Unmatched IDF mass (strong signal for NLI neutral/contradiction)
        F[i, 21] = sum(idf.get(w, 2.0) for w in (scb - sca)) / max(idf_b, 1e-6)
        F[i, 22] = sum(idf.get(w, 2.0) for w in (sca - scb)) / max(idf_a, 1e-6)

        na, nb = set(NUM_RE.findall(al)), set(NUM_RE.findall(bl))
        if na or nb:
            F[i, 23] = 1.0 if na == nb else 0.0
            F[i, 24] = 1.0 if (na and nb and na != nb) else 0.0

        nega = any(w in NEG_WORDS or w.endswith("n't") for w in al.split())
        negb = any(w in NEG_WORDS or w.endswith("n't") for w in bl.split())
        F[i, 25] = float(nega)
        F[i, 26] = float(negb)
        F[i, 27] = float(nega != negb)

        if include_cross:
            cf = []
            ua = list(sca - scb)[:8]
            ub = list(scb - sca)[:8]
            for wb in ub:
                cf.append("HU:" + wb)
            for wa in ua:
                for wb in ub:
                    cf.append(f"X:{wa}|{wb}")
            cross_feats.append(cf)
    return F, cross_feats

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("sentence_pair", name)
    k1, k2 = ("premise", "hypothesis") if name == "snli" else ("sentence1", "sentence2")
    tr_a, tr_b = [r[k1] for r in train_rows], [r[k2] for r in train_rows]
    ev_a, ev_b = [r[k1] for r in eval_rows], [r[k2] for r in eval_rows]

    idf = build_idf(tr_a + tr_b)
    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=120000, sublinear_tf=True)
    w_vec.fit(tr_a + tr_b)
    Xa_tr, Xb_tr = w_vec.transform(tr_a), w_vec.transform(tr_b)
    Xa_ev, Xb_ev = w_vec.transform(ev_a), w_vec.transform(ev_b)

    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=120000, sublinear_tf=True)
    c_vec.fit(tr_a + tr_b)
    Ca_tr, Cb_tr = c_vec.transform(tr_a), c_vec.transform(tr_b)
    Ca_ev, Cb_ev = c_vec.transform(ev_a), c_vec.transform(ev_b)

    wcos_tr = np.asarray(Xa_tr.multiply(Xb_tr).sum(axis=1), dtype=np.float32)
    wcos_ev = np.asarray(Xa_ev.multiply(Xb_ev).sum(axis=1), dtype=np.float32)
    ccos_tr = np.asarray(Ca_tr.multiply(Cb_tr).sum(axis=1), dtype=np.float32)
    ccos_ev = np.asarray(Ca_ev.multiply(Cb_ev).sum(axis=1), dtype=np.float32)

    use_cross = (name == "snli")
    F_tr_raw, cf_tr = extract_dense_and_cross(tr_a, tr_b, idf, include_cross=use_cross)
    F_ev_raw, cf_ev = extract_dense_and_cross(ev_a, ev_b, idf, include_cross=use_cross)

    D_tr = np.hstack([F_tr_raw, wcos_tr, ccos_tr])
    D_ev = np.hstack([F_ev_raw, wcos_ev, ccos_ev])

    # Degree-2 polynomial expansion of the 30 dense similarity features!
    poly = PolynomialFeatures(degree=2, include_bias=False)
    scaler = StandardScaler()
    P_tr = csr_matrix(scaler.fit_transform(poly.fit_transform(D_tr)))
    P_ev = csr_matrix(scaler.transform(poly.transform(D_ev)))

    # Strict 90/10 internal dev split from train for alpha selection
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(tr_a))
    n_dev = min(max(int(0.10 * len(tr_a)), 400), 8000)
    dev_idx, sub_idx = perm[:n_dev], perm[n_dev:]

    if name == "stsb":
        X_tr = hstack([P_tr * 0.4, abs(Xa_tr - Xb_tr) * 0.2, Xa_tr.multiply(Xb_tr) * 0.4, Ca_tr.multiply(Cb_tr) * 0.4]).tocsr()
        X_ev = hstack([P_ev * 0.4, abs(Xa_ev - Xb_ev) * 0.2, Xa_ev.multiply(Xb_ev) * 0.4, Ca_ev.multiply(Cb_ev) * 0.4]).tocsr()
        tr_y = np.array([float(r["label"]) for r in train_rows], dtype=np.float32)
        ev_y = np.array([float(r["label"]) for r in eval_rows], dtype=np.float32)
        best_a, best_sc = 50.0, -1.0
        for a in (10.0, 50.0, 200.0, 500.0):
            m = Ridge(alpha=a, solver="lsqr", tol=1e-3).fit(X_tr[sub_idx], tr_y[sub_idx])
            p = np.clip(m.predict(X_tr[dev_idx]), 0.0, 5.0)
            sc = evaluate_cls(tr_y[dev_idx], p, "stsb")["avg_corr"]
            if sc > best_sc: best_sc, best_a = sc, a
        clf = Ridge(alpha=best_a, solver="lsqr", tol=1e-3).fit(X_tr, tr_y)
        preds = np.clip(clf.predict(X_ev), 0.0, 5.0)
    else:
        parts_tr = [P_tr * 0.15, Xa_tr, Xb_tr, abs(Xa_tr - Xb_tr), Xa_tr.multiply(Xb_tr), Ca_tr.multiply(Cb_tr)]
        parts_ev = [P_ev * 0.15, Xa_ev, Xb_ev, abs(Xa_ev - Xb_ev), Xa_ev.multiply(Xb_ev), Ca_ev.multiply(Cb_ev)]
        if use_cross:
            hasher = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False)
            parts_tr.append(normalize(hasher.transform(cf_tr), norm="l2") * 1.2)
            parts_ev.append(normalize(hasher.transform(cf_ev), norm="l2") * 1.2)
        X_tr = hstack(parts_tr).tocsr()
        X_ev = hstack(parts_ev).tocsr()

        tr_y = np.array([int(r["label"]) for r in train_rows])
        ev_y = np.array([int(r["label"]) for r in eval_rows])
        n_cls = int(tr_y.max()) + 1
        Y_tr = np.full((len(tr_y), n_cls), -1.0, dtype=np.float32)
        Y_tr[np.arange(len(tr_y)), tr_y] = 1.0

        best_a, best_sc = 5.0, -1.0
        for a in (2.0, 8.0, 30.0):
            m = Ridge(alpha=a, solver="lsqr", tol=1e-3).fit(X_tr[sub_idx], Y_tr[sub_idx])
            p = m.predict(X_tr[dev_idx]).argmax(axis=1)
            sc = float((p == tr_y[dev_idx]).mean())
            if sc > best_sc: best_sc, best_a = sc, a
        clf = Ridge(alpha=best_a, solver="lsqr", tol=1e-3).fit(X_tr, Y_tr)
        preds = clf.predict(X_ev).argmax(axis=1)

    metrics = evaluate_cls(ev_y, preds, name)
    save_hl_result(3, "sentence_pair", name, "Poly2 Soft-Align + Cross-WordPairs + Multi-Scale TF-IDF + Dev-Tuned Ridge", eval_split, len(tr_a), len(ev_a), metrics, time.time() - t0, notes=f"dev_alpha={best_a}, dev_sc={best_sc:.4f}")

if __name__ == "__main__":
    for ds in ["mrpc", "stsb", "snli"]:
        run_dataset(ds)
