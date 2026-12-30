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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold, StratifiedKFold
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


class LexicalNLICrossTable:
    """
    Learns exact non-neural Naive Bayes log-odds P(label | w_premise, w_hypothesis) and P(label | unm_h)
    strictly from training folds for NLI entailment/neutral/contradiction!
    """
    def __init__(self, stop, min_count=4, smoothing=2.0):
        self.stop = stop
        self.min_count = min_count
        self.smoothing = smoothing

    def fit(self, s1_list, s2_list, y):
        pair_c = collections.defaultdict(lambda: np.zeros(3, dtype=np.float64))
        unmh_c = collections.defaultdict(lambda: np.zeros(3, dtype=np.float64))
        cls_tot = np.zeros(3, dtype=np.float64)

        for s1, s2, lbl in zip(s1_list, s2_list, y):
            c = int(lbl)
            cls_tot[c] += 1.0
            t1 = tok_words(s1)
            t2 = tok_words(s2)
            set1 = set(t1)
            set2 = set(t2)
            rem1 = [w for w in dict.fromkeys(t1) if w not in self.stop and w not in set2][:10]
            rem2 = [w for w in dict.fromkeys(t2) if w not in self.stop and w not in set1][:10]
            for w2 in rem2:
                unmh_c[w2][c] += 1.0
                for w1 in rem1:
                    pair_c[(w1, w2)][c] += 1.0

        prior = (cls_tot + 1.0) / np.sum(cls_tot + 1.0)
        self.prior = prior
        sm = self.smoothing
        self.pair_lo = {}
        for k, cnt in pair_c.items():
            tot = float(np.sum(cnt))
            if tot >= self.min_count:
                p = (cnt + sm * prior) / (tot + sm)
                self.pair_lo[k] = np.log(p / prior)

        self.unmh_lo = {}
        for w2, cnt in unmh_c.items():
            tot = float(np.sum(cnt))
            if tot >= self.min_count:
                p = (cnt + sm * prior) / (tot + sm)
                self.unmh_lo[w2] = np.log(p / prior)
        return self

    def transform(self, s1_list, s2_list):
        out = np.zeros((len(s1_list), 15), dtype=np.float64)
        zeros3 = np.zeros(3, dtype=np.float64)
        for i, (s1, s2) in enumerate(zip(s1_list, s2_list)):
            t1 = tok_words(s1)
            t2 = tok_words(s2)
            set1 = set(t1)
            set2 = set(t2)
            rem1 = [w for w in dict.fromkeys(t1) if w not in self.stop and w not in set2][:10]
            rem2 = [w for w in dict.fromkeys(t2) if w not in self.stop and w not in set1][:10]

            if rem2:
                u_mat = np.array([self.unmh_lo.get(w2, zeros3) for w2 in rem2])
                out[i, 0:3] = np.sum(u_mat, axis=0)
                out[i, 3:6] = np.max(u_mat, axis=0)

            if rem1 and rem2:
                # For each unmatched hypothesis word, find best aligned premise word per class & overall
                p_list = []
                for w2 in rem2:
                    row_scores = [self.pair_lo.get((w1, w2)) for w1 in rem1 if (w1, w2) in self.pair_lo]
                    if row_scores:
                        arr = np.array(row_scores)
                        p_list.append(np.max(arr, axis=0))
                if p_list:
                    pm = np.array(p_list)
                    out[i, 6:9] = np.sum(pm, axis=0)
                    out[i, 9:12] = np.max(pm, axis=0)
                    out[i, 12:15] = np.min(pm, axis=0)
        return out


def extract_dense_and_svd_features(s1_list, s2_list, w_vec, c_vec, svd_model, idf, stop, pmi):
    tf1 = w_vec.transform(s1_list)
    tf2 = w_vec.transform(s2_list)
    cf1 = c_vec.transform(s1_list)
    cf2 = c_vec.transform(s2_list)

    # Closed-form Truncated SVD distributional sentence representations
    u1 = svd_model.transform(tf1)
    u2 = svd_model.transform(tf2)
    n1 = np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-8)
    n2 = np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-8)
    u1_n = u1 / n1
    u2_n = u2 / n2
    svd_cos = np.sum(u1_n * u2_n, axis=1)
    svd_l2 = np.linalg.norm(u1_n - u2_n, axis=1)
    svd_l1 = np.sum(np.abs(u1_n - u2_n), axis=1)

    # Token-level SVD soft word alignment using SVD components (V^T columns = word embeddings!)
    # comp: (k_svd, V_words) -> normalize word vectors
    vocab_map = w_vec.vocabulary_
    comp = svd_model.components_  # (K, V)
    w_norms = np.maximum(np.linalg.norm(comp, axis=0), 1e-8)

    w_cos = np.asarray(tf1.multiply(tf2).sum(axis=1)).ravel()
    w_l1 = np.asarray(np.abs(tf1 - tf2).sum(axis=1)).ravel()
    diff_w = tf1 - tf2
    w_l2 = np.sqrt(np.asarray(diff_w.multiply(diff_w).sum(axis=1)).ravel())

    c_cos = np.asarray(cf1.multiply(cf2).sum(axis=1)).ravel()
    c_l1 = np.asarray(np.abs(cf1 - cf2).sum(axis=1)).ravel()

    n = len(s1_list)
    feats = np.zeros((n, 40), dtype=np.float64)
    feats[:, 0] = w_cos
    feats[:, 1] = w_l1
    feats[:, 2] = w_l2
    feats[:, 3] = c_cos
    feats[:, 4] = c_l1
    feats[:, 5] = w_cos * c_cos
    feats[:, 6] = np.abs(w_cos - c_cos)
    feats[:, 32] = svd_cos
    feats[:, 33] = svd_l2
    feats[:, 34] = svd_l1
    feats[:, 35] = svd_cos * w_cos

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

        cset1 = {w for w in set1 if w not in stop}
        cset2 = {w for w in set2 if w not in stop}
        cinter = cset1 & cset2
        idf1 = sum(idf.get(w, default_idf) for w in cset1)
        idf2 = sum(idf.get(w, default_idf) for w in cset2)
        idf_in = sum(idf.get(w, default_idf) for w in cinter)
        idf_cont1 = idf_in / max(1e-6, idf1) if cset1 else 1.0
        idf_cont2 = idf_in / max(1e-6, idf2) if cset2 else 1.0
        idf_jacc = idf_in / max(1e-6, idf1 + idf2 - idf_in) if (cset1 or cset2) else 1.0

        unmatched_2 = idf2 - idf_in
        unmatched_1 = idf1 - idf_in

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

        # Token-to-token SVD cosine alignment (Earth-Mover / Max-Alignment over content tokens!)
        idx1 = [vocab_map[w] for w in cset1 if w in vocab_map]
        idx2 = [vocab_map[w] for w in cset2 if w in vocab_map]
        if idx1 and idx2:
            E1 = (comp[:, idx1] / w_norms[idx1]).T  # (n1, K)
            E2 = (comp[:, idx2] / w_norms[idx2])    # (K, n2)
            sim_mat = E1 @ E2                       # (n1, n2)
            max_2to1 = np.max(sim_mat, axis=0)
            max_1to2 = np.max(sim_mat, axis=1)
            svd_tok_mean_2 = float(np.mean(max_2to1))
            svd_tok_min_2 = float(np.min(max_2to1))
            svd_tok_mean_1 = float(np.mean(max_1to2))
            svd_tok_min_1 = float(np.min(max_1to2))
        else:
            svd_tok_mean_2 = float(svd_cos[i])
            svd_tok_min_2 = float(svd_cos[i])
            svd_tok_mean_1 = float(svd_cos[i])
            svd_tok_min_1 = float(svd_cos[i])

        bg1 = set(zip(t1, t1[1:]))
        bg2 = set(zip(t2, t2[1:]))
        bg_jacc = len(bg1 & bg2) / max(1, len(bg1 | bg2)) if (bg1 or bg2) else 1.0
        bg_cont2 = len(bg1 & bg2) / max(1, len(bg2)) if bg2 else 1.0

        tg1 = set(zip(t1, t1[1:], t1[2:]))
        tg2 = set(zip(t2, t2[1:], t2[2:]))
        tg_jacc = len(tg1 & tg2) / max(1, len(tg1 | tg2)) if (tg1 or tg2) else 1.0

        st1 = {w[:5] for w in cset1}
        st2 = {w[:5] for w in cset2}
        st_jacc = len(st1 & st2) / max(1, len(st1 | st2)) if (st1 or st2) else 1.0
        st_cont2 = len(st1 & st2) / max(1, len(st2)) if st2 else 1.0

        lcs = lcs_length(t1[:50], t2[:50])
        lcs_r1 = lcs / max(1, min(len(t1), 50))
        lcs_r2 = lcs / max(1, min(len(t2), 50))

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
        feats[i, 36] = svd_tok_mean_2
        feats[i, 37] = svd_tok_min_2
        feats[i, 38] = svd_tok_mean_1
        feats[i, 39] = svd_tok_min_1

    svd_inter = np.hstack([np.abs(u1_n - u2_n), u1_n * u2_n])
    return feats, svd_inter, tf1, tf2, cf1, cf2


def build_snli_cross_features(s1_list, s2_list, stop, n_hash=2**21):
    hasher = FeatureHasher(n_features=n_hash, input_type="string", alternate_sign=False)

    def gen():
        for s1, s2 in zip(s1_list, s2_list):
            t1 = tok_words(s1)
            t2 = tok_words(s2)
            set1 = set(t1)
            set2 = set(t2)
            c1 = [w for w in dict.fromkeys(t1) if w not in stop][:15]
            c2 = [w for w in dict.fromkeys(t2) if w not in stop][:15]
            feats = []
            if t2:
                feats.append(f"H_FIRST2={'_'.join(t2[:2])}")
                feats.append(f"H_LAST2={'_'.join(t2[-2:])}")
            for w2 in c2:
                if w2 not in set1:
                    feats.append(f"UNM_H={w2}")
                    feats.append(f"UNM_HS={w2[:5]}")
                else:
                    feats.append(f"MAT_H={w2}")
            for w1 in c1:
                if w1 not in set2:
                    feats.append(f"UNM_P={w1}")
            rem1 = [w for w in c1 if w not in set2][:11]
            rem2 = [w for w in c2 if w not in set1][:11]
            for w1 in rem1:
                for w2 in rem2:
                    feats.append(f"XP={w1}>{w2}")
            has_neg_h = any(w in _NEG_WORDS or w.endswith("n't") for w in t2)
            if has_neg_h:
                for w2 in c2[:6]:
                    feats.append(f"NEGH_{w2}")
            yield feats

    return hasher.transform(gen())


def run_snli():
    if common.result_exists(3, "sentence_pair", "snli"):
        return
    t0 = time.time()
    n_jobs = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "snli")
    tr_rows = [r for r in common.load_jsonl(os.path.join(dpath, "train.jsonl")) if r["label"] != -1]
    ev_rows = [r for r in common.load_jsonl(os.path.join(dpath, "test.jsonl")) if r["label"] != -1]

    s1_tr = [r["premise"] for r in tr_rows]
    s2_tr = [r["hypothesis"] for r in tr_rows]
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)

    s1_ev = [r["premise"] for r in ev_rows]
    s2_ev = [r["hypothesis"] for r in ev_rows]
    y_ev = np.array([int(r["label"]) for r in ev_rows], dtype=np.int64)

    idf, stop, pmi = fit_corpus_stats(s1_tr, s2_tr)
    w_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=140000, sublinear_tf=True, dtype=np.float64)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=100000, sublinear_tf=True, dtype=np.float64)
    all_tr_sents = list(dict.fromkeys(s1_tr + s2_tr))
    Xw_corpus = w_vec.fit_transform(all_tr_sents)
    c_vec.fit(all_tr_sents)

    svd = TruncatedSVD(n_components=64, random_state=42)
    svd.fit(Xw_corpus)

    # 5-fold Out-of-Fold Lexical NLI Translation Log-Odds Table strictly on train.jsonl!
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lex_nli = np.zeros((len(tr_rows), 15), dtype=np.float64)
    for f_tr, f_va in skf.split(s1_tr, y_tr):
        tbl = LexicalNLICrossTable(stop).fit(
            [s1_tr[i] for i in f_tr], [s2_tr[i] for i in f_tr], y_tr[f_tr]
        )
        oof_lex_nli[f_va] = tbl.transform([s1_tr[i] for i in f_va], [s2_tr[i] for i in f_va])
    full_tbl = LexicalNLICrossTable(stop).fit(s1_tr, s2_tr, y_tr)
    ev_lex_nli = full_tbl.transform(s1_ev, s2_ev)

    d_tr, svd_tr, tf1_tr, tf2_tr, cf1_tr, cf2_tr = extract_dense_and_svd_features(
        s1_tr, s2_tr, w_vec, c_vec, svd, idf, stop, pmi
    )
    d_ev, svd_ev, tf1_ev, tf2_ev, cf1_ev, cf2_ev = extract_dense_and_svd_features(
        s1_ev, s2_ev, w_vec, c_vec, svd, idf, stop, pmi
    )

    dense_tr_raw = np.hstack([d_tr, oof_lex_nli])
    dense_ev_raw = np.hstack([d_ev, ev_lex_nli])

    poly = PolynomialFeatures(degree=2, include_bias=True)
    scaler = StandardScaler()
    dp_tr = scaler.fit_transform(poly.fit_transform(dense_tr_raw))
    dp_ev = scaler.transform(poly.transform(dense_ev_raw))

    xp_tr = build_snli_cross_features(s1_tr, s2_tr, stop, n_hash=2**21)
    xp_ev = build_snli_cross_features(s1_ev, s2_ev, stop, n_hash=2**21)

    # Purely sparse lexical + char + 2M cross-pair matrix (~150 nnz/row -> 12x faster lsqr & sharper L2 conditioning!)
    X_sp_tr = sparse.hstack([
        0.80 * tf1_tr,
        1.30 * tf2_tr,
        0.95 * np.abs(tf1_tr - tf2_tr),
        1.15 * tf1_tr.multiply(tf2_tr),
        0.75 * cf2_tr,
        0.75 * np.abs(cf1_tr - cf2_tr),
        0.55 * xp_tr,
    ], format="csr")

    X_sp_ev = sparse.hstack([
        0.80 * tf1_ev,
        1.30 * tf2_ev,
        0.95 * np.abs(tf1_ev - tf2_ev),
        1.15 * tf1_ev.multiply(tf2_ev),
        0.75 * cf2_ev,
        0.75 * np.abs(cf1_ev - cf2_ev),
        0.55 * xp_ev,
    ], format="csr")

    # Dense degree-2 polynomial + SVD interaction block solved via exact closed-form Cholesky!
    X_dn_poly_tr = np.hstack([dp_tr, svd_tr])
    X_dn_poly_ev = np.hstack([dp_ev, svd_ev])

    def _solve_dense_cholesky(Xd, y_vec, lam=250.0):
        Y_oh = np.where(np.eye(3, dtype=np.float64)[y_vec] == 1.0, 1.0, -1.0)
        D_p = Xd.shape[1]
        reg = lam * np.eye(D_p, dtype=np.float64)
        reg[0, 0] = 1e-6  # PolynomialFeatures bias term at col 0
        return linalg.solve(Xd.T @ Xd + reg, Xd.T @ Y_oh, assume_a="pos")

    def _solve_snli_3cls(X_mat, y_vec, damp):
        sd = math.sqrt(damp)
        def _one(c):
            return lsqr(X_mat, np.where(y_vec == c, 1.0, -1.0), damp=sd, atol=1e-6, btol=1e-6, iter_lim=220)[0]
        with ThreadPoolExecutor(max_workers=3) as ex:
            return np.column_stack(list(ex.map(_one, range(3))))

    # Carve internal 25,000-row validation split strictly from train.jsonl to tune & stack all 3 non-neural specialists!
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(tr_rows))
    dv_idx, sub_tr_idx = perm[:25000], perm[25000:]

    best_damp = 20.0
    best_dev_acc = -1.0
    best_dv_sp = None
    for damp in [8.0, 20.0, 45.0]:
        W_sub = _solve_snli_3cls(X_sp_tr[sub_tr_idx], y_tr[sub_tr_idx], damp)
        sc_dv = X_sp_tr[dv_idx] @ W_sub
        acc = float(np.mean(np.argmax(sc_dv, axis=1) == y_tr[dv_idx]))
        if acc > best_dev_acc:
            best_dev_acc = acc
            best_damp = damp
            best_dv_sp = sc_dv

    W_dn_sub = _solve_dense_cholesky(X_dn_poly_tr[sub_tr_idx], y_tr[sub_tr_idx], lam=300.0)
    dv_dn = X_dn_poly_tr[dv_idx] @ W_dn_sub

    et_tr_dense = np.hstack([dense_tr_raw, svd_tr])
    et_ev_dense = np.hstack([dense_ev_raw, svd_ev])
    et_sub = ExtraTreesClassifier(n_estimators=200, max_depth=28, min_samples_leaf=4, n_jobs=n_jobs, random_state=42)
    et_sub.fit(et_tr_dense[sub_tr_idx[:180000]], y_tr[sub_tr_idx[:180000]])
    dv_et = 2.0 * et_sub.predict_proba(et_tr_dense[dv_idx]) - 1.0

    # Fit closed-form Meta-Ridge stacker strictly on the 25,000-row internal train-dev split!
    Z_dv = np.hstack([best_dv_sp, dv_dn, dv_et, np.ones((len(dv_idx), 1), dtype=np.float64)])
    Y_dv_oh = np.eye(3, dtype=np.float64)[y_tr[dv_idx]]
    reg_m = 25.0 * np.eye(Z_dv.shape[1], dtype=np.float64)
    reg_m[-1, -1] = 1e-6
    W_meta = linalg.solve(Z_dv.T @ Z_dv + reg_m, Z_dv.T @ Y_dv_oh, assume_a="pos")
    ens_acc = float(np.mean(np.argmax(Z_dv @ W_meta, axis=1) == y_tr[dv_idx]))
    print(f"  [snli train-dev] sparse_acc={100*best_dev_acc:.2f}%, meta_ens_acc={100*ens_acc:.2f}% (best damp={best_damp})", flush=True)

    # Refit all 3 specialists on 100% of train.jsonl and evaluate ONCE on official test.jsonl
    W_sp_full = _solve_snli_3cls(X_sp_tr, y_tr, best_damp)
    W_dn_full = _solve_dense_cholesky(X_dn_poly_tr, y_tr, lam=300.0)
    et_full = ExtraTreesClassifier(n_estimators=240, max_depth=30, min_samples_leaf=3, n_jobs=n_jobs, random_state=42)
    sub_all = rng.choice(len(tr_rows), size=min(240000, len(tr_rows)), replace=False)
    et_full.fit(et_tr_dense[sub_all], y_tr[sub_all])

    Z_ev = np.hstack([
        X_sp_ev @ W_sp_full,
        X_dn_poly_ev @ W_dn_full,
        2.0 * et_full.predict_proba(et_ev_dense) - 1.0,
        np.ones((len(ev_rows), 1), dtype=np.float64),
    ])
    final_scores = Z_ev @ W_meta

    preds = np.argmax(final_scores, axis=1)
    metrics = common.eval_accuracy(y_ev, preds)
    common.save_result(
        iteration=3,
        category="sentence_pair",
        dataset="snli",
        method="OOF Lexical NLI Log-Odds Tables + Truncated-SVD Token Alignment + 2M Cross-Pair Closed-Form Ridge + ExtraTrees Ensemble",
        eval_split="test",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_mrpc():
    if common.result_exists(3, "sentence_pair", "mrpc"):
        return
    t0 = time.time()
    n_jobs = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "mrpc")
    tr_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    ev_rows = common.load_jsonl(os.path.join(dpath, "test.jsonl"))

    s1_tr = [r["sentence1"] for r in tr_rows]
    s2_tr = [r["sentence2"] for r in tr_rows]
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)

    s1_ev = [r["sentence1"] for r in ev_rows]
    s2_ev = [r["sentence2"] for r in ev_rows]
    y_ev = np.array([int(r["label"]) for r in ev_rows], dtype=np.int64)

    def build_fold(a_tr, b_tr, a_ev, b_ev):
        idf, stop, pmi = fit_corpus_stats(a_tr, b_tr)
        w_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=70000, sublinear_tf=True, dtype=np.float64)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=70000, sublinear_tf=True, dtype=np.float64)
        Xw_c = w_vec.fit_transform(a_tr + b_tr)
        c_vec.fit(a_tr + b_tr)
        svd = TruncatedSVD(n_components=48, random_state=42).fit(Xw_c)

        d_tr, svd_tr, tf1_tr, tf2_tr, cf1_tr, cf2_tr = extract_dense_and_svd_features(a_tr, b_tr, w_vec, c_vec, svd, idf, stop, pmi)
        d_ev, svd_ev, tf1_ev, tf2_ev, cf1_ev, cf2_ev = extract_dense_and_svd_features(a_ev, b_ev, w_vec, c_vec, svd, idf, stop, pmi)

        poly = PolynomialFeatures(degree=2, include_bias=True)
        scaler = StandardScaler()
        dp_tr = scaler.fit_transform(poly.fit_transform(d_tr))
        dp_ev = scaler.transform(poly.transform(d_ev))

        X_tr_sp = sparse.hstack([
            0.35 * sparse.csr_matrix(dp_tr),
            0.50 * sparse.csr_matrix(svd_tr),
            np.abs(tf1_tr - tf2_tr),
            1.2 * tf1_tr.multiply(tf2_tr),
            0.85 * np.abs(cf1_tr - cf2_tr),
            0.95 * cf1_tr.multiply(cf2_tr),
        ], format="csr")
        X_ev_sp = sparse.hstack([
            0.35 * sparse.csr_matrix(dp_ev),
            0.50 * sparse.csr_matrix(svd_ev),
            np.abs(tf1_ev - tf2_ev),
            1.2 * tf1_ev.multiply(tf2_ev),
            0.85 * np.abs(cf1_ev - cf2_ev),
            0.95 * cf1_ev.multiply(cf2_ev),
        ], format="csr")
        return X_tr_sp, X_ev_sp, np.hstack([d_tr, svd_tr]), np.hstack([d_ev, svd_ev])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_ridge = np.zeros(len(tr_rows), dtype=np.float64)
    oof_et = np.zeros(len(tr_rows), dtype=np.float64)

    for f_tr, f_va in skf.split(s1_tr, y_tr):
        Xsp_tr, Xsp_va, Xdn_tr, Xdn_va = build_fold(
            [s1_tr[i] for i in f_tr], [s2_tr[i] for i in f_tr],
            [s1_tr[i] for i in f_va], [s2_tr[i] for i in f_va],
        )
        w = lsqr(Xsp_tr, np.where(y_tr[f_tr] == 1, 1.0, -1.0), damp=math.sqrt(15.0), atol=1e-7, btol=1e-7, iter_lim=300)[0]
        oof_ridge[f_va] = Xsp_va @ w

        et = ExtraTreesClassifier(n_estimators=400, max_depth=None, min_samples_leaf=2, n_jobs=n_jobs, random_state=42)
        et.fit(Xdn_tr, y_tr[f_tr])
        oof_et[f_va] = 2.0 * et.predict_proba(Xdn_va)[:, 1] - 1.0

    best_acc = -1.0
    best_cfg = (0.5, 0.0)
    for alpha in np.linspace(0.0, 1.0, 21):
        comb = alpha * oof_ridge + (1.0 - alpha) * oof_et
        for th in np.linspace(-0.25, 0.25, 51):
            acc = float(np.mean((comb >= th).astype(np.int64) == y_tr))
            if acc > best_acc:
                best_acc = acc
                best_cfg = (float(alpha), float(th))
    print(f"  [mrpc 5-fold train-CV] best ridge_alpha={best_cfg[0]:.2f}, th={best_cfg[1]:.3f} (CV acc={100*best_acc:.2f}%)")

    Xsp_tr, Xsp_ev, Xdn_tr, Xdn_ev = build_fold(s1_tr, s2_tr, s1_ev, s2_ev)
    w_fin = lsqr(Xsp_tr, np.where(y_tr == 1, 1.0, -1.0), damp=math.sqrt(15.0), atol=1e-7, btol=1e-7, iter_lim=300)[0]
    ev_r = Xsp_ev @ w_fin
    et_fin = ExtraTreesClassifier(n_estimators=500, max_depth=None, min_samples_leaf=2, n_jobs=n_jobs, random_state=42).fit(Xdn_tr, y_tr)
    ev_e = 2.0 * et_fin.predict_proba(Xdn_ev)[:, 1] - 1.0

    preds = ((best_cfg[0] * ev_r + (1.0 - best_cfg[0]) * ev_e) >= best_cfg[1]).astype(np.int64)
    metrics = common.eval_mrpc(y_ev, preds)
    common.save_result(
        iteration=3,
        category="sentence_pair",
        dataset="mrpc",
        method="Truncated-SVD Token Alignment + Multi-Granular IDF/PMI/LCS + Closed-Form Ridge & ExtraTrees OOF-Calibrated Ensemble",
        eval_split="test",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_stsb():
    if common.result_exists(3, "sentence_pair", "stsb"):
        return
    t0 = time.time()
    n_jobs = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "stsb")
    tr_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    ev_rows = common.load_jsonl(os.path.join(dpath, "validation.jsonl"))

    s1_tr = [r["sentence1"] for r in tr_rows]
    s2_tr = [r["sentence2"] for r in tr_rows]
    y_tr = np.array([float(r["label"]) for r in tr_rows], dtype=np.float64)

    s1_ev = [r["sentence1"] for r in ev_rows]
    s2_ev = [r["sentence2"] for r in ev_rows]
    y_ev = np.array([float(r["label"]) for r in ev_rows], dtype=np.float64)

    def build_fold(a_tr, b_tr, a_ev, b_ev):
        idf, stop, pmi = fit_corpus_stats(a_tr, b_tr)
        w_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=70000, sublinear_tf=True, dtype=np.float64)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=70000, sublinear_tf=True, dtype=np.float64)
        Xw_c = w_vec.fit_transform(a_tr + b_tr)
        c_vec.fit(a_tr + b_tr)
        svd = TruncatedSVD(n_components=64, random_state=42).fit(Xw_c)

        d_tr, svd_tr, tf1_tr, tf2_tr, cf1_tr, cf2_tr = extract_dense_and_svd_features(a_tr, b_tr, w_vec, c_vec, svd, idf, stop, pmi)
        d_ev, svd_ev, tf1_ev, tf2_ev, cf1_ev, cf2_ev = extract_dense_and_svd_features(a_ev, b_ev, w_vec, c_vec, svd, idf, stop, pmi)

        poly = PolynomialFeatures(degree=2, include_bias=True)
        scaler = StandardScaler()
        dp_tr = scaler.fit_transform(poly.fit_transform(d_tr))
        dp_ev = scaler.transform(poly.transform(d_ev))

        X_tr_sp = sparse.hstack([
            0.40 * sparse.csr_matrix(dp_tr),
            0.55 * sparse.csr_matrix(svd_tr),
            np.abs(tf1_tr - tf2_tr),
            1.25 * tf1_tr.multiply(tf2_tr),
            0.85 * np.abs(cf1_tr - cf2_tr),
            1.05 * cf1_tr.multiply(cf2_tr),
        ], format="csr")
        X_ev_sp = sparse.hstack([
            0.40 * sparse.csr_matrix(dp_ev),
            0.55 * sparse.csr_matrix(svd_ev),
            np.abs(tf1_ev - tf2_ev),
            1.25 * tf1_ev.multiply(tf2_ev),
            0.85 * np.abs(cf1_ev - cf2_ev),
            1.05 * cf1_ev.multiply(cf2_ev),
        ], format="csr")
        return X_tr_sp, X_ev_sp, np.hstack([d_tr, svd_tr]), np.hstack([d_ev, svd_ev])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_ridge = np.zeros(len(tr_rows), dtype=np.float64)
    oof_et = np.zeros(len(tr_rows), dtype=np.float64)

    for f_tr, f_va in kf.split(s1_tr):
        Xsp_tr, Xsp_va, Xdn_tr, Xdn_va = build_fold(
            [s1_tr[i] for i in f_tr], [s2_tr[i] for i in f_tr],
            [s1_tr[i] for i in f_va], [s2_tr[i] for i in f_va],
        )
        ym = float(np.mean(y_tr[f_tr]))
        w = lsqr(Xsp_tr, y_tr[f_tr] - ym, damp=math.sqrt(25.0), atol=1e-7, btol=1e-7, iter_lim=300)[0]
        oof_ridge[f_va] = np.clip(Xsp_va @ w + ym, 0.0, 5.0)

        et = ExtraTreesRegressor(n_estimators=400, max_depth=None, min_samples_leaf=2, n_jobs=n_jobs, random_state=42)
        et.fit(Xdn_tr, y_tr[f_tr])
        oof_et[f_va] = np.clip(et.predict(Xdn_va), 0.0, 5.0)

    best_corr = -1.0
    best_alpha = 0.5
    for alpha in np.linspace(0.0, 1.0, 41):
        comb = np.clip(alpha * oof_ridge + (1.0 - alpha) * oof_et, 0.0, 5.0)
        sc = common.eval_stsb(y_tr, comb)["avg_corr"]
        if sc > best_corr:
            best_corr = sc
            best_alpha = float(alpha)
    print(f"  [stsb 5-fold train-CV] best ridge_alpha={best_alpha:.3f} (CV avg_corr={best_corr:.2f})")

    Xsp_tr, Xsp_ev, Xdn_tr, Xdn_ev = build_fold(s1_tr, s2_tr, s1_ev, s2_ev)
    ym = float(np.mean(y_tr))
    w_fin = lsqr(Xsp_tr, y_tr - ym, damp=math.sqrt(25.0), atol=1e-7, btol=1e-7, iter_lim=300)[0]
    ev_r = np.clip(Xsp_ev @ w_fin + ym, 0.0, 5.0)
    et_fin = ExtraTreesRegressor(n_estimators=500, max_depth=None, min_samples_leaf=2, n_jobs=n_jobs, random_state=42).fit(Xdn_tr, y_tr)
    ev_e = np.clip(et_fin.predict(Xdn_ev), 0.0, 5.0)

    preds = np.clip(best_alpha * ev_r + (1.0 - best_alpha) * ev_e, 0.0, 5.0)
    metrics = common.eval_stsb(y_ev, preds)
    common.save_result(
        iteration=3,
        category="sentence_pair",
        dataset="stsb",
        method="Truncated-SVD Token Alignment + Multi-Granular IDF/PMI/LCS + Closed-Form Ridge & ExtraTrees OOF-Calibrated Ensemble",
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
