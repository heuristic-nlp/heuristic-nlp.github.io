import math
import re
import sys
import time
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")
from common import BENCHMARK_ROOT, load_jsonl, save_result

TOK_RE = re.compile(r"[a-zA-Z0-9']+")
NEG_WORDS = {"no", "not", "never", "none", "nobody", "nothing", "neither", "nowhere", "without", "cannot", "can't", "don't", "doesn't", "didn't", "won't", "isn't", "aren't", "wasn't", "weren't"}
STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "it", "this", "that", "and", "or", "but"}

def tokenize(s):
    return TOK_RE.findall(s.lower())

def ngrams(toks, n):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)} if len(toks) >= n else set()

def char_ngrams(s, n=4):
    s = " ".join(s.lower().split())
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()

def lcs_len(a, b):
    if len(a) > 35 or len(b) > 35: a, b = a[:35], b[:35]
    la, lb = len(a), len(b)
    if not la or not lb: return 0
    prev = [0] * (lb + 1)
    for ai in a:
        cur = [0] * (lb + 1)
        for j, bj in enumerate(b):
            cur[j + 1] = prev[j] + 1 if ai == bj else (prev[j + 1] if prev[j + 1] > cur[j] else cur[j])
        prev = cur
    return prev[lb]

def make_idf(texts):
    df = Counter()
    for s in texts:
        for w in set(tokenize(s)):
            df[w] += 1
    N = len(texts)
    return {w: math.log((N + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}

def build_dense_features(s1_list, s2_list, w_vec, c_vec, idf_map, use_lcs=True):
    cos_w = np.asarray(w_vec.transform(s1_list).multiply(w_vec.transform(s2_list)).sum(axis=1)).ravel()
    cos_c = np.asarray(c_vec.transform(s1_list).multiply(c_vec.transform(s2_list)).sum(axis=1)).ravel()
    feats = np.zeros((len(s1_list), 28), dtype=np.float32)
    feats[:, 0], feats[:, 1] = cos_w, cos_c
    for i, (a, b) in enumerate(zip(s1_list, s2_list)):
        ta, tb = tokenize(a), tokenize(b)
        sa, sb = set(ta), set(tb)
        inter, union = sa & sb, sa | sb
        la, lb = len(ta), len(tb)
        feats[i, 2] = len(inter) / len(union) if union else 0.0
        feats[i, 3] = len(inter) / len(sa) if sa else 0.0
        feats[i, 4] = len(inter) / len(sb) if sb else 0.0
        feats[i, 5] = (2 * len(inter)) / (len(sa) + len(sb)) if (sa or sb) else 0.0
        w_inter = sum(idf_map.get(w, 1.0) for w in inter)
        w_sa = sum(idf_map.get(w, 1.0) for w in sa) + 1e-6
        w_sb = sum(idf_map.get(w, 1.0) for w in sb) + 1e-6
        feats[i, 6] = w_inter / w_sa
        feats[i, 7] = w_inter / w_sb
        feats[i, 8] = (2 * w_inter) / (w_sa + w_sb)
        ca, cb = sa - STOP, sb - STOP
        ci = len(ca & cb)
        feats[i, 9] = ci / len(ca | cb) if (ca or cb) else 0.0
        feats[i, 10] = ci / len(cb) if cb else 0.0
        b1, b2 = ngrams(ta, 2), ngrams(tb, 2)
        bi = len(b1 & b2)
        feats[i, 11] = bi / len(b1 | b2) if (b1 or b2) else 0.0
        feats[i, 12] = bi / len(b2) if b2 else 0.0
        t1, t2 = ngrams(ta, 3), ngrams(tb, 3)
        feats[i, 13] = len(t1 & t2) / len(t1 | t2) if (t1 or t2) else 0.0
        if use_lcs:
            cg1, cg2 = char_ngrams(a, 4), char_ngrams(b, 4)
            feats[i, 14] = len(cg1 & cg2) / len(cg1 | cg2) if (cg1 or cg2) else 0.0
        else:
            feats[i, 14] = cos_c[i]
        feats[i, 15] = abs(la - lb) / max(la, lb, 1)
        feats[i, 16] = min(la, lb) / max(la, lb, 1)
        feats[i, 17] = la - lb
        feats[i, 18] = len(sa - sb) / max(len(sa), 1)
        feats[i, 19] = len(sb - sa) / max(len(sb), 1)
        if use_lcs:
            lc = lcs_len(ta, tb)
            feats[i, 20] = (2.0 * lc) / max(la + lb, 1)
            feats[i, 21] = lc / max(lb, 1)
        else:
            feats[i, 20], feats[i, 21] = feats[i, 5], feats[i, 4]
        na, nb = sum(w in NEG_WORDS for w in ta), sum(w in NEG_WORDS for w in tb)
        feats[i, 22] = float((na > 0) != (nb > 0))
        feats[i, 23] = float(abs(na - nb))
        da = {w for w in sa if any(c.isdigit() for c in w)}
        db = {w for w in sb if any(c.isdigit() for c in w)}
        feats[i, 24] = len(da & db) / len(da | db) if (da or db) else 1.0
        feats[i, 25] = float(da != db)
        pa = set(re.findall(r"\b[A-Z][a-z]+\b", a))
        pb = set(re.findall(r"\b[A-Z][a-z]+\b", b))
        feats[i, 26] = len(pa & pb) / len(pa | pb) if (pa or pb) else 1.0
        feats[i, 27] = min(len(a), len(b)) / max(len(a), len(b), 1)
    return feats

def diff_texts(s1_list, s2_list):
    ho, po = [], []
    for a, b in zip(s1_list, s2_list):
        ta, tb = tokenize(a), tokenize(b)
        sa, sb = set(ta), set(tb)
        ho.append(" ".join(w for w in tb if w not in sa))
        po.append(" ".join(w for w in ta if w not in sb))
    return ho, po

def run_snli():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "snli"
    tr = [r for r in load_jsonl(ds_dir / "train.jsonl") if int(r["label"]) != -1]
    ev = [r for r in load_jsonl(ds_dir / "test.jsonl") if int(r["label"]) != -1]
    s1_tr, s2_tr = [r["premise"] for r in tr], [r["hypothesis"] for r in tr]
    y_tr = np.array([int(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["premise"] for r in ev], [r["hypothesis"] for r in ev]
    y_ev = np.array([int(r["label"]) for r in ev])

    idf_map = make_idf(s1_tr[:100000] + s2_tr[:100000])
    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=80000, dtype=np.float32).fit(s1_tr[:100000] + s2_tr[:100000])
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=10, sublinear_tf=True, max_features=60000, dtype=np.float32).fit(s1_tr[:60000] + s2_tr[:60000])

    D_tr = build_dense_features(s1_tr, s2_tr, w_vec, c_vec, idf_map, use_lcs=False)
    D_ev = build_dense_features(s1_ev, s2_ev, w_vec, c_vec, idf_map, use_lcs=False)
    sc = StandardScaler()
    D_tr_s = csr_matrix(sc.fit_transform(D_tr), dtype=np.float32)
    D_ev_s = csr_matrix(sc.transform(D_ev), dtype=np.float32)

    ho_tr, po_tr = diff_texts(s1_tr, s2_tr)
    ho_ev, po_ev = diff_texts(s1_ev, s2_ev)

    hyp_v = TfidfVectorizer(ngram_range=(1, 3), min_df=5, sublinear_tf=True, max_features=140000, dtype=np.float32)
    prem_v = TfidfVectorizer(ngram_range=(1, 2), min_df=10, sublinear_tf=True, max_features=80000, dtype=np.float32)
    ho_v = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=100000, dtype=np.float32)
    po_v = TfidfVectorizer(ngram_range=(1, 2), min_df=10, sublinear_tf=True, max_features=60000, dtype=np.float32)
    hc_v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, sublinear_tf=True, max_features=60000, dtype=np.float32)

    X_tr = hstack([D_tr_s, hyp_v.fit_transform(s2_tr), prem_v.fit_transform(s1_tr), ho_v.fit_transform(ho_tr), po_v.fit_transform(po_tr), hc_v.fit_transform(s2_tr)]).tocsr()
    X_ev = hstack([D_ev_s, hyp_v.transform(s2_ev), prem_v.transform(s1_ev), ho_v.transform(ho_ev), po_v.transform(po_ev), hc_v.transform(s2_ev)]).tocsr()

    Y_tr = np.zeros((len(y_tr), 3), dtype=np.float32)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_tr))
    dev_idx, fit_idx = perm[:10000], perm[10000:]
    best_a, best_d = 2.0, -1.0
    for a in [1.0, 3.0]:
        reg = Ridge(alpha=a, solver="lsqr", tol=1e-2, max_iter=100).fit(X_tr[fit_idx], Y_tr[fit_idx])
        ad = accuracy_score(y_tr[dev_idx], np.argmax(reg.predict(X_tr[dev_idx]), axis=1))
        if ad > best_d:
            best_d, best_a = ad, a

    reg = Ridge(alpha=best_a, solver="lsqr", tol=1e-2, max_iter=100).fit(X_tr, Y_tr)
    acc = accuracy_score(y_ev, np.argmax(reg.predict(X_ev), axis=1)) * 100.0
    save_result(3, "sentence_pair", "snli", f"Dense(28)+P+H+H_only+P_only+H_char TF-IDF + closed-form Ridge(lsqr, a={best_a})", "test", len(tr), len(ev), {"accuracy": acc, "internal_dev_acc": best_d * 100.0}, time.time() - t0)

def run_mrpc():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "mrpc"
    tr, ev = load_jsonl(ds_dir / "train.jsonl"), load_jsonl(ds_dir / "test.jsonl")
    s1_tr, s2_tr = [r["sentence1"] for r in tr], [r["sentence2"] for r in tr]
    y_tr = np.array([int(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["sentence1"] for r in ev], [r["sentence2"] for r in ev]
    y_ev = np.array([int(r["label"]) for r in ev])
    idf_map = make_idf(s1_tr + s2_tr)
    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float32).fit(s1_tr + s2_tr)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=120000, dtype=np.float32).fit(s1_tr + s2_tr)
    D_tr = build_dense_features(s1_tr, s2_tr, w_vec, c_vec, idf_map, True)
    D_ev = build_dense_features(s1_ev, s2_ev, w_vec, c_vec, idf_map, True)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    sc = StandardScaler()
    X_tr_p = poly.fit_transform(sc.fit_transform(D_tr))
    X_ev_p = poly.transform(sc.transform(D_ev))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_tr))
    dev_idx, fit_idx = perm[:400], perm[400:]
    pr_d = Ridge(alpha=200.0, solver="lsqr").fit(X_tr_p[fit_idx], y_tr[fit_idx]).predict(X_tr_p[dev_idx])
    pe_d = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(D_tr[fit_idx], y_tr[fit_idx]).predict_proba(D_tr[dev_idx])[:, 1]
    best_cfg, best_acc = (0.5, 0.5), -1.0
    for w_et in [0.0, 0.3, 0.5, 0.7, 1.0]:
        bl = (1.0 - w_et) * pr_d + w_et * pe_d
        for th in np.linspace(0.35, 0.65, 31):
            a = accuracy_score(y_tr[dev_idx], (bl >= th).astype(int))
            if a > best_acc:
                best_acc, best_cfg = a, (w_et, float(th))
    w_et, th = best_cfg
    ridge = Ridge(alpha=200.0, solver="lsqr").fit(X_tr_p, y_tr)
    et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(D_tr, y_tr)
    preds = (((1.0 - w_et) * ridge.predict(X_ev_p) + w_et * et.predict_proba(D_ev)[:, 1]) >= th).astype(int)
    save_result(3, "sentence_pair", "mrpc", f"Dense(28) Poly2-Ridge(lsqr) + ExtraTrees ensemble (w={w_et:.1f}, th={th:.2f})", "test", len(tr), len(ev), {"accuracy": accuracy_score(y_ev, preds) * 100.0, "f1": f1_score(y_ev, preds) * 100.0}, time.time() - t0)

def run_stsb():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "stsb"
    tr, ev = load_jsonl(ds_dir / "train.jsonl"), load_jsonl(ds_dir / "validation.jsonl")
    s1_tr, s2_tr = [r["sentence1"] for r in tr], [r["sentence2"] for r in tr]
    y_tr = np.array([float(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["sentence1"] for r in ev], [r["sentence2"] for r in ev]
    y_ev = np.array([float(r["label"]) for r in ev])
    idf_map = make_idf(s1_tr + s2_tr)
    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float32).fit(s1_tr + s2_tr)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=120000, dtype=np.float32).fit(s1_tr + s2_tr)
    D_tr = build_dense_features(s1_tr, s2_tr, w_vec, c_vec, idf_map, True)
    D_ev = build_dense_features(s1_ev, s2_ev, w_vec, c_vec, idf_map, True)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    sc = StandardScaler()
    X_tr_p = poly.fit_transform(sc.fit_transform(D_tr))
    X_ev_p = poly.transform(sc.transform(D_ev))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_tr))
    dev_idx, fit_idx = perm[:600], perm[600:]
    pr_d = np.clip(Ridge(alpha=200.0, solver="lsqr").fit(X_tr_p[fit_idx], y_tr[fit_idx]).predict(X_tr_p[dev_idx]), 0.0, 5.0)
    pf_d = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(D_tr[fit_idx], y_tr[fit_idx]).predict(D_tr[dev_idx])
    pe_d = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(D_tr[fit_idx], y_tr[fit_idx]).predict(D_tr[dev_idx])
    best_w, best_c = 0.5, -1.0
    for w_tr in [0.0, 0.25, 0.5, 0.75, 1.0]:
        bl = (1.0 - w_tr) * pr_d + w_tr * (0.5 * pf_d + 0.5 * pe_d)
        c = 0.5 * (pearsonr(y_tr[dev_idx], bl).statistic + spearmanr(y_tr[dev_idx], bl).statistic)
        if c > best_c:
            best_c, best_w = c, w_tr
    ridge = Ridge(alpha=200.0, solver="lsqr").fit(X_tr_p, y_tr)
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(D_tr, y_tr)
    et = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(D_tr, y_tr)
    preds = np.clip((1.0 - best_w) * np.clip(ridge.predict(X_ev_p), 0.0, 5.0) + best_w * (0.5 * rf.predict(D_ev) + 0.5 * et.predict(D_ev)), 0.0, 5.0)
    p, s = pearsonr(y_ev, preds).statistic * 100.0, spearmanr(y_ev, preds).statistic * 100.0
    save_result(3, "sentence_pair", "stsb", f"Dense(28) Poly2-Ridge(lsqr) + RF + ExtraTrees ensemble (w_tree={best_w:.2f})", "validation", len(tr), len(ev), {"avg_corr": 0.5 * (p + s), "pearson": p, "spearman": s}, time.time() - t0)

if __name__ == "__main__":
    run_snli(); run_mrpc(); run_stsb()
