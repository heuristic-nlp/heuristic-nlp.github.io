import collections
from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
import sys
import time
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_NUM_RE = re.compile(r"\b(?:\d+(?:[.,]\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|fifty|hundred|thousand|million|billion)\b")
_NEG_WORDS = {
    "no", "not", "none", "nobody", "nothing", "neither", "nowhere", "never",
    "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "won't",
}


def tok_words(s):
    return _WORD_RE.findall(s.lower())


def lcs_length(a, b):
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0
    dp = [0] * (lb + 1)
    for x in a:
        prev = 0
        for j in range(1, lb + 1):
            tmp = dp[j]
            if x == b[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = tmp
    return dp[lb]


def fit_corpus_stats(s1_list, s2_list, max_sents_pmi=120000):
    """Fits IDF, high-frequency stopword set, and intra-sentence word co-occurrence PMI strictly on train."""
    df = collections.Counter()
    cooc = collections.Counter()
    n_docs = 0

    step = max(1, len(s1_list) // max_sents_pmi)
    seen_sents = set()
    for idx in range(len(s1_list)):
        for s in (s1_list[idx], s2_list[idx]):
            if s in seen_sents and len(s1_list) > 20000:
                continue
            seen_sents.add(s)
            ws = sorted(set(tok_words(s)))
            if not ws:
                continue
            n_docs += 1
            df.update(ws)

    stop = {w for w, c in df.items() if c > 0.12 * max(1, n_docs)}
    idf = {w: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}

    # Build positive PMI table over non-stopword tokens with df >= 5 across paired train sentences
    valid_vocab = {w for w, c in df.items() if c >= 5 and w not in stop}
    pair_n = 0
    w_pair_df = collections.Counter()
    for idx in range(0, len(s1_list), step):
        u1 = [w for w in set(tok_words(s1_list[idx])) if w in valid_vocab][:25]
        u2 = [w for w in set(tok_words(s2_list[idx])) if w in valid_vocab][:25]
        all_u = sorted(set(u1) | set(u2))
        if len(all_u) < 2:
            continue
        pair_n += 1
        w_pair_df.update(all_u)
        for i in range(len(all_u)):
            wi = all_u[i]
            for j in range(i + 1, len(all_u)):
                cooc[(wi, all_u[j])] += 1

    pmi = {}
    for (u, v), c_uv in cooc.items():
        if c_uv < 3:
            continue
        val = math.log((c_uv * pair_n) / max(1.0, float(w_pair_df[u] * w_pair_df[v])))
        if val > 0.2:
            pmi[(u, v)] = val
    return idf, stop, pmi


def extract_dense_pair_features(s1_list, s2_list, w_vec, c_vec, idf, stop, pmi):
    tf1 = w_vec.transform(s1_list)
    tf2 = w_vec.transform(s2_list)
    cf1 = c_vec.transform(s1_list)
    cf2 = c_vec.transform(s2_list)

    w_cos = np.asarray(tf1.multiply(tf2).sum(axis=1)).ravel()
    w_l1 = np.asarray(np.abs(tf1 - tf2).sum(axis=1)).ravel()
    diff_w = tf1 - tf2
    w_l2 = np.sqrt(np.asarray(diff_w.multiply(diff_w).sum(axis=1)).ravel())

    c_cos = np.asarray(cf1.multiply(cf2).sum(axis=1)).ravel()
    c_l1 = np.asarray(np.abs(cf1 - cf2).sum(axis=1)).ravel()

    n = len(s1_list)
    feats = np.zeros((n, 32), dtype=np.float64)
    feats[:, 0] = w_cos
    feats[:, 1] = w_l1
    feats[:, 2] = w_l2
    feats[:, 3] = c_cos
    feats[:, 4] = c_l1
    feats[:, 5] = w_cos * c_cos
    feats[:, 6] = np.abs(w_cos - c_cos)

    default_idf = 4.0
    for i, (s1, s2) in enumerate(zip(s1_list, s2_list)):
        t1 = tok_words(s1)
        t2 = tok_words(s2)
        set1, set2 = set(t1), set(t2)
        inter = set1 & set2
        union_n = max(1, len(set1 | set2))
        jacc1 = len(inter) / union_n
        dice1 = (2.0 * len(inter)) / max(1, len(set1) + len(set2))
        cont1 = len(inter) / max(1, len(set1))
        cont2 = len(inter) / max(1, len(set2))

        # Content-only (non-stopword) IDF-weighted overlaps
        cset1 = {w for w in set1 if w not in stop}
        cset2 = {w for w in set2 if w not in stop}
        cinter = cset1 & cset2
        idf1 = sum(idf.get(w, default_idf) for w in cset1)
        idf2 = sum(idf.get(w, default_idf) for w in cset2)
        idf_in = sum(idf.get(w, default_idf) for w in cinter)
        idf_cont1 = idf_in / max(1e-6, idf1) if cset1 else 1.0
        idf_cont2 = idf_in / max(1e-6, idf2) if cset2 else 1.0
        idf_jacc = idf_in / max(1e-6, idf1 + idf2 - idf_in) if (cset1 or cset2) else 1.0

        # Unmatched content IDF mass in s2 (critical for NLI entailment vs neutral/contradiction!)
        unmatched_2 = idf2 - idf_in
        unmatched_1 = idf1 - idf_in

        # PMI soft alignment over unmatched content tokens
        rem1 = [w for w in cset1 if w not in cinter]
        rem2 = [w for w in cset2 if w not in cinter]
        pmi_2to1 = 0.0
        if rem2 and cset1:
            tot_p = 0.0
            for w2 in rem2:
                best_p = 0.0
                for w1 in cset1:
                    k = (w1, w2) if w1 < w2 else (w2, w1)
                    v = pmi.get(k, 0.0)
                    if v > best_p:
                        best_p = v
                tot_p += best_p
            pmi_2to1 = tot_p / len(rem2)

        pmi_1to2 = 0.0
        if rem1 and cset2:
            tot_p = 0.0
            for w1 in rem1:
                best_p = 0.0
                for w2 in cset2:
                    k = (w1, w2) if w1 < w2 else (w2, w1)
                    v = pmi.get(k, 0.0)
                    if v > best_p:
                        best_p = v
                tot_p += best_p
            pmi_1to2 = tot_p / len(rem1)

        # Bigram & trigram overlaps
        bg1 = set(zip(t1, t1[1:]))
        bg2 = set(zip(t2, t2[1:]))
        bg_jacc = len(bg1 & bg2) / max(1, len(bg1 | bg2)) if (bg1 or bg2) else 1.0
        bg_cont2 = len(bg1 & bg2) / max(1, len(bg2)) if bg2 else 1.0

        tg1 = set(zip(t1, t1[1:], t1[2:]))
        tg2 = set(zip(t2, t2[1:], t2[2:]))
        tg_jacc = len(tg1 & tg2) / max(1, len(tg1 | tg2)) if (tg1 or tg2) else 1.0

        # Prefix-5 stem overlap (handles morphological variants like accused/accusing, jump/jumps)
        st1 = {w[:5] for w in cset1}
        st2 = {w[:5] for w in cset2}
        st_jacc = len(st1 & st2) / max(1, len(st1 | st2)) if (st1 or st2) else 1.0
        st_cont2 = len(st1 & st2) / max(1, len(st2)) if st2 else 1.0

        # Sequence order: normalized LCS
        lcs = lcs_length(t1[:50], t2[:50])
        lcs_r1 = lcs / max(1, min(len(t1), 50))
        lcs_r2 = lcs / max(1, min(len(t2), 50))

        # Negation & numbers
        neg1 = sum(1 for w in t1 if w in _NEG_WORDS or w.endswith("n't"))
        neg2 = sum(1 for w in t2 if w in _NEG_WORDS or w.endswith("n't"))
        neg_mismatch = float((neg1 > 0) != (neg2 > 0))

        nums1 = set(_NUM_RE.findall(s1.lower()))
        nums2 = set(_NUM_RE.findall(s2.lower()))
        num_jacc = len(nums1 & nums2) / max(1, len(nums1 | nums2)) if (nums1 or nums2) else 1.0
        num_conflict = float(bool(nums2 - nums1))

        len1, len2 = len(t1), len(t2)
        len_ratio = min(len1, len2) / max(1, max(len1, len2))
        len_signed = (len1 - len2) / max(1.0, 0.5 * (len1 + len2))

        feats[i, 7] = jacc1
        feats[i, 8] = dice1
        feats[i, 9] = cont1
        feats[i, 10] = cont2
        feats[i, 11] = idf_cont1
        feats[i, 12] = idf_cont2
        feats[i, 13] = idf_jacc
        feats[i, 14] = math.log1p(max(0.0, unmatched_1))
        feats[i, 15] = math.log1p(max(0.0, unmatched_2))
        feats[i, 16] = pmi_2to1
        feats[i, 17] = pmi_1to2
        feats[i, 18] = bg_jacc
        feats[i, 19] = bg_cont2
        feats[i, 20] = tg_jacc
        feats[i, 21] = st_jacc
        feats[i, 22] = st_cont2
        feats[i, 23] = lcs_r1
        feats[i, 24] = lcs_r2
        feats[i, 25] = float(neg1 > 0)
        feats[i, 26] = float(neg2 > 0)
        feats[i, 27] = neg_mismatch
        feats[i, 28] = num_jacc
        feats[i, 29] = num_conflict
        feats[i, 30] = len_ratio
        feats[i, 31] = len_signed

    return feats, tf1, tf2, cf1, cf2


def build_snli_cross_features(s1_list, s2_list, stop, n_hash=2**20):
    """Extracts ordered lexical cross-pairs (w_premise -> w_hypothesis) & unmatched tokens for NLI."""
    hasher = FeatureHasher(n_features=n_hash, input_type="string", alternate_sign=False)

    def gen():
        for s1, s2 in zip(s1_list, s2_list):
            t1 = tok_words(s1)
            t2 = tok_words(s2)
            set1 = set(t1)
            set2 = set(t2)
            c1 = [w for w in dict.fromkeys(t1) if w not in stop][:14]
            c2 = [w for w in dict.fromkeys(t2) if w not in stop][:14]
            feats = []
            # Unmatched hypothesis words (strong signal for neutral/contradiction)
            for w2 in c2:
                if w2 not in set1:
                    feats.append(f"UNM_H={w2}")
                else:
                    feats.append(f"MAT_H={w2}")
            for w1 in c1:
                if w1 not in set2:
                    feats.append(f"UNM_P={w1}")
            # Cross-word translation/entailment/contradiction pairs
            rem1 = [w for w in c1 if w not in set2][:10]
            rem2 = [w for w in c2 if w not in set1][:10]
            for w1 in rem1:
                for w2 in rem2:
                    feats.append(f"XP={w1}>{w2}")
            # Negation + hypothesis head interaction
            has_neg_h = any(w in _NEG_WORDS or w.endswith("n't") for w in t2)
            if has_neg_h:
                for w2 in c2[:6]:
                    feats.append(f"NEGH_{w2}")
            yield feats

    return hasher.transform(gen())


def run_snli():
    if common.result_exists(2, "sentence_pair", "snli"):
        return
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "snli")
    tr_rows = [r for r in common.load_jsonl(os.path.join(dpath, "train.jsonl")) if r["label"] != -1]
    ev_rows = [r for r in common.load_jsonl(os.path.join(dpath, "test.jsonl")) if r["label"] != -1]

    s1_tr = [r["premise"] for r in tr_rows]
    s2_tr = [r["hypothesis"] for r in tr_rows]
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)

    s1_ev = [r["premise"] for r in ev_rows]
    s2_ev = [r["hypothesis"] for r in ev_rows]
    y_ev = np.array([int(r["label"]) for r in ev_rows], dtype=np.int64)

    # Internal 95/5 dev split carved strictly from train.jsonl to tune damp
    n_dev = 25000
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(tr_rows))
    dv_idx, sub_tr_idx = perm[:n_dev], perm[n_dev:]

    def build_all(p_tr, h_tr, p_ev, h_ev):
        idf, stop, pmi = fit_corpus_stats(p_tr, h_tr)
        w_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=120000, sublinear_tf=True, dtype=np.float64)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=80000, sublinear_tf=True, dtype=np.float64)
        w_vec.fit(p_tr + h_tr)
        c_vec.fit(p_tr + h_tr)

        d_tr, tf1_tr, tf2_tr, cf1_tr, cf2_tr = extract_dense_pair_features(p_tr, h_tr, w_vec, c_vec, idf, stop, pmi)
        d_ev, tf1_ev, tf2_ev, cf1_ev, cf2_ev = extract_dense_pair_features(p_ev, h_ev, w_vec, c_vec, idf, stop, pmi)

        poly = PolynomialFeatures(degree=2, include_bias=True)
        scaler = StandardScaler()
        dp_tr = scaler.fit_transform(poly.fit_transform(d_tr))
        dp_ev = scaler.transform(poly.transform(d_ev))

        xp_tr = build_snli_cross_features(p_tr, h_tr, stop, n_hash=2**20)
        xp_ev = build_snli_cross_features(p_ev, h_ev, stop, n_hash=2**20)

        X_tr_mat = sparse.hstack([
            0.80 * tf1_tr,
            1.25 * tf2_tr,
            0.90 * np.abs(tf1_tr - tf2_tr),
            1.10 * tf1_tr.multiply(tf2_tr),
            0.70 * cf2_tr,
            0.70 * np.abs(cf1_tr - cf2_tr),
            0.45 * xp_tr,
        ], format="csr")

        X_ev_mat = sparse.hstack([
            0.80 * tf1_ev,
            1.25 * tf2_ev,
            0.90 * np.abs(tf1_ev - tf2_ev),
            1.10 * tf1_ev.multiply(tf2_ev),
            0.70 * cf2_ev,
            0.70 * np.abs(cf1_ev - cf2_ev),
            0.45 * xp_ev,
        ], format="csr")
        return X_tr_mat, X_ev_mat, dp_tr, dp_ev

    X_sub_tr, X_sub_dv, dp_sub_tr, dp_sub_dv = build_all(
        [s1_tr[i] for i in sub_tr_idx], [s2_tr[i] for i in sub_tr_idx],
        [s1_tr[i] for i in dv_idx], [s2_tr[i] for i in dv_idx],
    )
    y_sub_tr, y_sub_dv = y_tr[sub_tr_idx], y_tr[dv_idx]

    def _solve_dp(Xd, y_v, lam=200.0):
        Y_oh = np.where(np.eye(3, dtype=np.float64)[y_v] == 1.0, 1.0, -1.0)
        reg = lam * np.eye(Xd.shape[1], dtype=np.float64)
        reg[0, 0] = 1e-6
        return linalg.solve(Xd.T @ Xd + reg, Xd.T @ Y_oh, assume_a="pos")

    def _solve3(X_m, y_v, d_val, iters=220):
        sd = math.sqrt(d_val)
        def _one(c):
            return lsqr(X_m, np.where(y_v == c, 1.0, -1.0), damp=sd, atol=1e-6, btol=1e-6, iter_lim=iters)[0]
        with ThreadPoolExecutor(max_workers=3) as ex:
            return np.column_stack(list(ex.map(_one, range(3))))

    W_dp_sub = _solve_dp(dp_sub_tr, y_sub_tr)
    dv_dp_sc = dp_sub_dv @ W_dp_sub

    best_acc = -1.0
    best_damp = 8.0
    for damp in [3.0, 8.0, 20.0]:
        W = _solve3(X_sub_tr, y_sub_tr, damp, iters=220)
        acc = float(np.mean(np.argmax((X_sub_dv @ W) + 0.35 * dv_dp_sc, axis=1) == y_sub_dv))
        if acc > best_acc:
            best_acc = acc
            best_damp = damp
    print(f"  [snli train-dev] best damp={best_damp} (dev acc={100*best_acc:.2f}%)", flush=True)

    X_full_tr, X_full_ev, dp_full_tr, dp_full_ev = build_all(s1_tr, s2_tr, s1_ev, s2_ev)
    W_dp_full = _solve_dp(dp_full_tr, y_tr)
    W_final = _solve3(X_full_tr, y_tr, best_damp, iters=250)
    preds = np.argmax((X_full_ev @ W_final) + 0.35 * (dp_full_ev @ W_dp_full), axis=1)

    metrics = common.eval_accuracy(y_ev, preds)
    common.save_result(
        iteration=2,
        category="sentence_pair",
        dataset="snli",
        method="Cross-Sentence Lexical Pair Hashing + PMI/IDF Alignment + Sparse Difference/Hadamard + Closed-Form Ridge",
        eval_split="test",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_mrpc():
    if common.result_exists(2, "sentence_pair", "mrpc"):
        return
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "mrpc")
    tr_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    ev_rows = common.load_jsonl(os.path.join(dpath, "test.jsonl"))

    s1_tr = [r["sentence1"] for r in tr_rows]
    s2_tr = [r["sentence2"] for r in tr_rows]
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)

    s1_ev = [r["sentence1"] for r in ev_rows]
    s2_ev = [r["sentence2"] for r in ev_rows]
    y_ev = np.array([int(r["label"]) for r in ev_rows], dtype=np.int64)

    def build_mrpc_feats(a_tr, b_tr, a_ev, b_ev):
        idf, stop, pmi = fit_corpus_stats(a_tr, b_tr)
        w_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=60000, sublinear_tf=True, dtype=np.float64)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, dtype=np.float64)
        w_vec.fit(a_tr + b_tr)
        c_vec.fit(a_tr + b_tr)

        d_tr, tf1_tr, tf2_tr, cf1_tr, cf2_tr = extract_dense_pair_features(a_tr, b_tr, w_vec, c_vec, idf, stop, pmi)
        d_ev, tf1_ev, tf2_ev, cf1_ev, cf2_ev = extract_dense_pair_features(a_ev, b_ev, w_vec, c_vec, idf, stop, pmi)

        poly = PolynomialFeatures(degree=2, include_bias=True)
        scaler = StandardScaler()
        dp_tr = scaler.fit_transform(poly.fit_transform(d_tr))
        dp_ev = scaler.transform(poly.transform(d_ev))

        X_tr_m = sparse.hstack([
            0.35 * sparse.csr_matrix(dp_tr),
            np.abs(tf1_tr - tf2_tr),
            tf1_tr.multiply(tf2_tr),
            0.8 * np.abs(cf1_tr - cf2_tr),
            0.8 * cf1_tr.multiply(cf2_tr),
        ], format="csr")
        X_ev_m = sparse.hstack([
            0.35 * sparse.csr_matrix(dp_ev),
            np.abs(tf1_ev - tf2_ev),
            tf1_ev.multiply(tf2_ev),
            0.8 * np.abs(cf1_ev - cf2_ev),
            0.8 * cf1_ev.multiply(cf2_ev),
        ], format="csr")
        return X_tr_m, X_ev_m

    # Tune damp and decision threshold strictly on 5-fold CV of train.jsonl
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_scores = {damp: np.zeros(len(tr_rows), dtype=np.float64) for damp in [2.0, 6.0, 15.0, 35.0]}
    for f_tr, f_va in skf.split(s1_tr, y_tr):
        Xm_tr, Xm_va = build_mrpc_feats(
            [s1_tr[i] for i in f_tr], [s2_tr[i] for i in f_tr],
            [s1_tr[i] for i in f_va], [s2_tr[i] for i in f_va],
        )
        y_pm1 = np.where(y_tr[f_tr] == 1, 1.0, -1.0)
        for damp in oof_scores:
            w = lsqr(Xm_tr, y_pm1, damp=math.sqrt(damp), atol=1e-7, btol=1e-7, iter_lim=300)[0]
            oof_scores[damp][f_va] = Xm_va @ w

    best_acc = -1.0
    best_cfg = (15.0, 0.0)
    for damp, sc in oof_scores.items():
        for th in np.linspace(-0.30, 0.30, 61):
            acc = float(np.mean((sc >= th).astype(np.int64) == y_tr))
            if acc > best_acc:
                best_acc = acc
                best_cfg = (damp, float(th))
    print(f"  [mrpc 5-fold train-CV] best damp={best_cfg[0]}, th={best_cfg[1]:.3f} (CV acc={100*best_acc:.2f}%)")

    X_full_tr, X_full_ev = build_mrpc_feats(s1_tr, s2_tr, s1_ev, s2_ev)
    w_fin = lsqr(X_full_tr, np.where(y_tr == 1, 1.0, -1.0), damp=math.sqrt(best_cfg[0]), atol=1e-7, btol=1e-7, iter_lim=300)[0]
    preds = ((X_full_ev @ w_fin) >= best_cfg[1]).astype(np.int64)

    metrics = common.eval_mrpc(y_ev, preds)
    common.save_result(
        iteration=2,
        category="sentence_pair",
        dataset="mrpc",
        method="Multi-Granular IDF/PMI/Stem/LCS Alignment + Degree-2 Polynomial + Sparse Diff/Hadamard Closed-Form Ridge",
        eval_split="test",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_stsb():
    if common.result_exists(2, "sentence_pair", "stsb"):
        return
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "stsb")
    tr_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    ev_rows = common.load_jsonl(os.path.join(dpath, "validation.jsonl"))

    s1_tr = [r["sentence1"] for r in tr_rows]
    s2_tr = [r["sentence2"] for r in tr_rows]
    y_tr = np.array([float(r["label"]) for r in tr_rows], dtype=np.float64)

    s1_ev = [r["sentence1"] for r in ev_rows]
    s2_ev = [r["sentence2"] for r in ev_rows]
    y_ev = np.array([float(r["label"]) for r in ev_rows], dtype=np.float64)

    def build_stsb_feats(a_tr, b_tr, a_ev, b_ev):
        idf, stop, pmi = fit_corpus_stats(a_tr, b_tr)
        w_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=60000, sublinear_tf=True, dtype=np.float64)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, dtype=np.float64)
        w_vec.fit(a_tr + b_tr)
        c_vec.fit(a_tr + b_tr)

        d_tr, tf1_tr, tf2_tr, cf1_tr, cf2_tr = extract_dense_pair_features(a_tr, b_tr, w_vec, c_vec, idf, stop, pmi)
        d_ev, tf1_ev, tf2_ev, cf1_ev, cf2_ev = extract_dense_pair_features(a_ev, b_ev, w_vec, c_vec, idf, stop, pmi)

        poly = PolynomialFeatures(degree=2, include_bias=True)
        scaler = StandardScaler()
        dp_tr = scaler.fit_transform(poly.fit_transform(d_tr))
        dp_ev = scaler.transform(poly.transform(d_ev))

        X_tr_m = sparse.hstack([
            0.40 * sparse.csr_matrix(dp_tr),
            np.abs(tf1_tr - tf2_tr),
            1.2 * tf1_tr.multiply(tf2_tr),
            0.8 * np.abs(cf1_tr - cf2_tr),
            1.0 * cf1_tr.multiply(cf2_tr),
        ], format="csr")
        X_ev_m = sparse.hstack([
            0.40 * sparse.csr_matrix(dp_ev),
            np.abs(tf1_ev - tf2_ev),
            1.2 * tf1_ev.multiply(tf2_ev),
            0.8 * np.abs(cf1_ev - cf2_ev),
            1.0 * cf1_ev.multiply(cf2_ev),
        ], format="csr")
        return X_tr_m, X_ev_m

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = {damp: np.zeros(len(tr_rows), dtype=np.float64) for damp in [3.0, 10.0, 25.0, 60.0]}
    for f_tr, f_va in kf.split(s1_tr):
        Xm_tr, Xm_va = build_stsb_feats(
            [s1_tr[i] for i in f_tr], [s2_tr[i] for i in f_tr],
            [s1_tr[i] for i in f_va], [s2_tr[i] for i in f_va],
        )
        y_mean = float(np.mean(y_tr[f_tr]))
        yc = y_tr[f_tr] - y_mean
        for damp in oof_preds:
            w = lsqr(Xm_tr, yc, damp=math.sqrt(damp), atol=1e-7, btol=1e-7, iter_lim=300)[0]
            oof_preds[damp][f_va] = np.clip(Xm_va @ w + y_mean, 0.0, 5.0)

    best_corr = -1.0
    best_damp = 25.0
    for damp, pr in oof_preds.items():
        sc = common.eval_stsb(y_tr, pr)["avg_corr"]
        if sc > best_corr:
            best_corr = sc
            best_damp = damp
    print(f"  [stsb 5-fold train-CV] best damp={best_damp} (CV avg_corr={best_corr:.2f})")

    X_full_tr, X_full_ev = build_stsb_feats(s1_tr, s2_tr, s1_ev, s2_ev)
    y_mean = float(np.mean(y_tr))
    w_fin = lsqr(X_full_tr, y_tr - y_mean, damp=math.sqrt(best_damp), atol=1e-7, btol=1e-7, iter_lim=300)[0]
    preds = np.clip(X_full_ev @ w_fin + y_mean, 0.0, 5.0)

    metrics = common.eval_stsb(y_ev, preds)
    common.save_result(
        iteration=2,
        category="sentence_pair",
        dataset="stsb",
        method="Multi-Granular IDF/PMI/Stem/LCS Alignment + Degree-2 Polynomial + Sparse Diff/Hadamard Closed-Form Ridge",
        eval_split="validation",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    run_mrpc()
    run_stsb()
    run_snli()
