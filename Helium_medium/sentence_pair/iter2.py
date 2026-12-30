import math
import re
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_jsonl, save_result

TOK_RE = re.compile(r"[a-zA-Z0-9']+")
NEG_WORDS = {"no", "not", "never", "none", "nobody", "nothing", "neither", "nowhere", "without", "cannot", "can't", "don't", "doesn't", "didn't", "won't", "isn't", "aren't", "wasn't", "weren't"}


def tokenize(s):
    return TOK_RE.findall(s.lower())


def ngrams(toks, n):
    if len(toks) < n:
        return set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def lcs_len(a, b):
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0
    if la > 40 or lb > 40:
        a, b = a[:40], b[:40]
        la, lb = len(a), len(b)
    prev = [0] * (lb + 1)
    for i in range(la):
        ai = a[i]
        cur = [0] * (lb + 1)
        for j in range(lb):
            if ai == b[j]:
                cur[j + 1] = prev[j] + 1
            else:
                cur[j + 1] = prev[j + 1] if prev[j + 1] > cur[j] else cur[j]
        prev = cur
    return prev[lb]


def dense_pair_features(s1_list, s2_list, w_vec, c_vec):
    M1w = w_vec.transform(s1_list)
    M2w = w_vec.transform(s2_list)
    cos_w = np.asarray(M1w.multiply(M2w).sum(axis=1)).ravel()

    M1c = c_vec.transform(s1_list)
    M2c = c_vec.transform(s2_list)
    cos_c = np.asarray(M1c.multiply(M2c).sum(axis=1)).ravel()

    n = len(s1_list)
    feats = np.zeros((n, 22), dtype=np.float32)
    feats[:, 0] = cos_w
    feats[:, 1] = cos_c
    for i, (a, b) in enumerate(zip(s1_list, s2_list)):
        ta = tokenize(a)
        tb = tokenize(b)
        sa, sb = set(ta), set(tb)
        inter = len(sa & sb)
        union = len(sa | sb)
        la, lb = len(ta), len(tb)
        feats[i, 2] = inter / union if union else 0.0
        feats[i, 3] = inter / len(sa) if sa else 0.0
        feats[i, 4] = inter / len(sb) if sb else 0.0
        feats[i, 5] = (2 * inter) / (len(sa) + len(sb)) if (sa or sb) else 0.0

        # Bigrams & trigrams
        b1, b2 = ngrams(ta, 2), ngrams(tb, 2)
        bi = len(b1 & b2)
        feats[i, 6] = bi / len(b1 | b2) if (b1 or b2) else 0.0
        feats[i, 7] = bi / len(b1) if b1 else 0.0
        feats[i, 8] = bi / len(b2) if b2 else 0.0

        t1, t2 = ngrams(ta, 3), ngrams(tb, 3)
        ti = len(t1 & t2)
        feats[i, 9] = ti / len(t1 | t2) if (t1 or t2) else 0.0

        # Length & difference stats
        feats[i, 10] = abs(la - lb) / max(la, lb, 1)
        feats[i, 11] = min(la, lb) / max(la, lb, 1)
        feats[i, 12] = la - lb
        feats[i, 13] = len(sa - sb) / max(len(sa), 1)
        feats[i, 14] = len(sb - sa) / max(len(sb), 1)

        # LCS ratio (skip for huge SNLI? No, capped at 40 tokens so fast)
        lc = lcs_len(ta, tb)
        feats[i, 15] = (2.0 * lc) / max(la + lb, 1)
        feats[i, 16] = lc / max(lb, 1)

        # Negation mismatch
        na = sum(1 for w in ta if w in NEG_WORDS)
        nb = sum(1 for w in tb if w in NEG_WORDS)
        feats[i, 17] = float((na > 0) != (nb > 0))
        feats[i, 18] = float(abs(na - nb))

        # Digits mismatch
        da = {w for w in sa if any(c.isdigit() for c in w)}
        db = {w for w in sb if any(c.isdigit() for c in w)}
        if da or db:
            feats[i, 19] = len(da & db) / len(da | db)
            feats[i, 20] = float(da != db)
        else:
            feats[i, 19] = 1.0
            feats[i, 20] = 0.0

        # Exact char len ratio
        feats[i, 21] = min(len(a), len(b)) / max(len(a), len(b), 1)
    return feats


def run_snli():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "snli"
    tr = [r for r in load_jsonl(ds_dir / "train.jsonl") if int(r["label"]) != -1]
    ev = [r for r in load_jsonl(ds_dir / "test.jsonl") if int(r["label"]) != -1]
    s1_tr, s2_tr = [r["premise"] for r in tr], [r["hypothesis"] for r in tr]
    y_tr = np.array([int(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["premise"] for r in ev], [r["hypothesis"] for r in ev]
    y_ev = np.array([int(r["label"]) for r in ev])

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=150000)
    w_vec.fit(s1_tr[:150000] + s2_tr[:150000])
    c_vec.fit(s1_tr[:100000] + s2_tr[:100000])

    # Dense similarity features
    D_tr = dense_pair_features(s1_tr, s2_tr, w_vec, c_vec)
    D_ev = dense_pair_features(s1_ev, s2_ev, w_vec, c_vec)
    scaler = StandardScaler()
    D_tr_s = csr_matrix(scaler.fit_transform(D_tr))
    D_ev_s = csr_matrix(scaler.transform(D_ev))

    # Sparse hypothesis + premise TF-IDF features (crucial for NLI cues & lexical entailment)
    hyp_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000)
    prem_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=120000)
    X_tr = hstack([D_tr_s, hyp_vec.fit_transform(s2_tr), prem_vec.fit_transform(s1_tr)]).tocsr()
    X_ev = hstack([D_ev_s, hyp_vec.transform(s2_ev), prem_vec.transform(s1_ev)]).tocsr()

    clf = RidgeClassifier(alpha=2.0, solver="lsqr", tol=1e-4)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_ev)
    acc = accuracy_score(y_ev, preds) * 100.0
    save_result(2, "sentence_pair", "snli", "Dense overlap/LCS/negation + sparse P+H TF-IDF(1-2g) + Ridge(lsqr)", "test", len(tr), len(ev), {"accuracy": acc}, time.time() - t0)


def run_mrpc():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "mrpc"
    tr = load_jsonl(ds_dir / "train.jsonl")
    ev = load_jsonl(ds_dir / "test.jsonl")
    s1_tr, s2_tr = [r["sentence1"] for r in tr], [r["sentence2"] for r in tr]
    y_tr = np.array([int(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["sentence1"] for r in ev], [r["sentence2"] for r in ev]
    y_ev = np.array([int(r["label"]) for r in ev])

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=100000)
    w_vec.fit(s1_tr + s2_tr)
    c_vec.fit(s1_tr + s2_tr)

    D_tr = dense_pair_features(s1_tr, s2_tr, w_vec, c_vec)
    D_ev = dense_pair_features(s1_ev, s2_ev, w_vec, c_vec)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(D_tr)
    X_ev = scaler.transform(D_ev)

    clf = RidgeClassifier(alpha=10.0, solver="lsqr")
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_ev)
    acc = accuracy_score(y_ev, preds) * 100.0
    f1 = f1_score(y_ev, preds) * 100.0
    save_result(2, "sentence_pair", "mrpc", "Rich dense similarity/LCS/ngram/digit/negation + Ridge(lsqr)", "test", len(tr), len(ev), {"accuracy": acc, "f1": f1}, time.time() - t0)


def run_stsb():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "stsb"
    tr = load_jsonl(ds_dir / "train.jsonl")
    ev = load_jsonl(ds_dir / "validation.jsonl")
    s1_tr, s2_tr = [r["sentence1"] for r in tr], [r["sentence2"] for r in tr]
    y_tr = np.array([float(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["sentence1"] for r in ev], [r["sentence2"] for r in ev]
    y_ev = np.array([float(r["label"]) for r in ev])

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=100000)
    w_vec.fit(s1_tr + s2_tr)
    c_vec.fit(s1_tr + s2_tr)

    D_tr = dense_pair_features(s1_tr, s2_tr, w_vec, c_vec)
    D_ev = dense_pair_features(s1_ev, s2_ev, w_vec, c_vec)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(D_tr)
    X_ev = scaler.transform(D_ev)

    reg = Ridge(alpha=5.0, solver="lsqr")
    reg.fit(X_tr, y_tr)
    preds = np.clip(reg.predict(X_ev), 0.0, 5.0)
    p = pearsonr(y_ev, preds).statistic * 100.0
    s = spearmanr(y_ev, preds).statistic * 100.0
    save_result(2, "sentence_pair", "stsb", "Rich dense similarity/LCS/ngram/digit/negation + Ridge(lsqr)", "validation", len(tr), len(ev), {"avg_corr": 0.5 * (p + s), "pearson": p, "spearman": s}, time.time() - t0)


def main():
    run_snli()
    run_mrpc()
    run_stsb()


if __name__ == "__main__":
    main()
