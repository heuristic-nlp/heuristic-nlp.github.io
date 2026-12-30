import collections
from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr, svds
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import KFold
from sklearn.naive_bayes import ComplementNB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common


def word_shape(w):
    out = []
    for ch in w:
        if ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        else:
            out.append(ch)
    s = "".join(out)
    comp = [s[0]] if s else []
    for ch in s[1:]:
        if ch != comp[-1]:
            comp.append(ch)
    return s[:10], "".join(comp)[:8]


def build_bio_mask(tags, is_bio):
    K = len(tags)
    allowed = np.ones((K, K), dtype=bool)
    allowed_start = np.ones(K, dtype=bool)
    if not is_bio:
        return allowed_start, allowed
    for j, tj in enumerate(tags):
        if tj.startswith("I-"):
            ent_j = tj[2:]
            allowed_start[j] = False
            for i, ti in enumerate(tags):
                if ti == "O":
                    allowed[i, j] = False
                elif (ti.startswith("B-") or ti.startswith("I-")) and ti[2:] != ent_j:
                    allowed[i, j] = False
    return allowed_start, allowed


def induce_svd_brown_clusters(token_seqs, k_dim=24, max_ctx_words=600):
    """
    Learns purely non-neural distributional context clusters (SVD-quantized Brown-style bit prefixes)
    strictly from training token sequences using closed-form PPMI + Truncated SVD.
    """
    freq = collections.Counter()
    for seq in token_seqs:
        for w in seq:
            freq[w.lower()] += 1

    vocab = [w for w, c in freq.items() if c >= 2]
    if len(vocab) < k_dim + 10:
        return {}
    w2i = {w: i for i, w in enumerate(vocab)}
    top_ctx = [w for w, _ in freq.most_common(max_ctx_words)]
    c2i = {w: i for i, w in enumerate(top_ctx)}
    C = len(top_ctx)
    # Columns: [left-1 (C), right+1 (C), left-2 (C//2), right+2 (C//2)]
    half_C = max(1, C // 2)
    total_cols = 2 * C + 2 * half_C

    cooc = collections.Counter()
    for seq in token_seqs:
        lows = [w.lower() for w in seq]
        n = len(lows)
        for i, wl in enumerate(lows):
            ri = w2i.get(wl)
            if ri is None:
                continue
            if i >= 1 and lows[i - 1] in c2i:
                cooc[(ri, c2i[lows[i - 1]])] += 1.0
            if i + 1 < n and lows[i + 1] in c2i:
                cooc[(ri, C + c2i[lows[i + 1]])] += 1.0
            if i >= 2 and lows[i - 2] in c2i and c2i[lows[i - 2]] < half_C:
                cooc[(ri, 2 * C + c2i[lows[i - 2]])] += 0.5
            if i + 2 < n and lows[i + 2] in c2i and c2i[lows[i + 2]] < half_C:
                cooc[(ri, 2 * C + half_C + c2i[lows[i + 2]])] += 0.5

    if not cooc:
        return {}
    rows, cols, vals = zip(*((r, c, v) for (r, c), v in cooc.items()))
    M = sparse.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(len(vocab), total_cols))
    total_sum = float(M.sum()) + 1e-9
    r_sum = np.asarray(M.sum(axis=1)).ravel() + 1e-9
    c_sum = np.asarray(M.sum(axis=0)).ravel() + 1e-9

    # Compute Positive PMI on nonzero entries
    M_coo = M.tocoo()
    pmi_vals = np.maximum(0.0, np.log((M_coo.data * total_sum) / (r_sum[M_coo.row] * c_sum[M_coo.col])))
    P = sparse.csr_matrix((pmi_vals, (M_coo.row, M_coo.col)), shape=M.shape)

    k_eff = min(k_dim, min(P.shape) - 2)
    if k_eff < 4:
        return {}
    u, s, _ = svds(P, k=k_eff)
    # Sort singular vectors from largest singular value to smallest!
    order = np.argsort(s)[::-1]
    emb = u[:, order] * np.sqrt(s[order])

    # Quantize top-12 ordered SVD directions into hierarchical bit-string prefixes (lengths 4, 8, 12)
    med = np.median(emb[:, :12], axis=0)
    bits = (emb[:, :12] >= med).astype(np.int8)
    cluster_map = {}
    for idx, w in enumerate(vocab):
        bstr = "".join("1" if b else "0" for b in bits[idx])
        cluster_map[w] = (bstr[:4], bstr[:8], bstr[:12])
    return cluster_map


class LexiconPriorExtractor:
    def __init__(self, tags, is_bio=False, smoothing=1.5):
        self.tags = list(tags)
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.K = len(self.tags)
        self.is_bio = is_bio
        self.smoothing = smoothing
        if is_bio:
            self.ent_types = sorted({t[2:] for t in self.tags if t.startswith("B-") or t.startswith("I-")})
            self.ent2id = {e: i for i, e in enumerate(self.ent_types)}
        else:
            self.ent_types = []
            self.ent2id = {}

    def fit(self, token_seqs, tag_seqs):
        K = self.K
        self.global_counts = np.zeros(K, dtype=np.float64)
        self.word_counts = collections.defaultdict(lambda: np.zeros(K, dtype=np.float64))
        self.low_counts = collections.defaultdict(lambda: np.zeros(K, dtype=np.float64))
        self.suf3_counts = collections.defaultdict(lambda: np.zeros(K, dtype=np.float64))
        self.gazetteer = collections.defaultdict(set)

        for toks, tgs in zip(token_seqs, tag_seqs):
            n = len(toks)
            for w, tg in zip(toks, tgs):
                tid = self.tag2id[tg]
                self.global_counts[tid] += 1.0
                self.word_counts[w][tid] += 1.0
                wl = w.lower()
                self.low_counts[wl][tid] += 1.0
                if len(wl) >= 3:
                    self.suf3_counts[wl[-3:]][tid] += 1.0

            if self.is_bio:
                i = 0
                while i < n:
                    tg = tgs[i]
                    if tg.startswith("B-"):
                        etype = tg[2:]
                        j = i + 1
                        while j < n and tgs[j] == f"I-{etype}":
                            j += 1
                        if 1 <= (j - i) <= 5:
                            span_low = tuple(tok.lower() for tok in toks[i:j])
                            if (j - i) >= 2 or toks[i][0].isupper() or toks[i].startswith(("@", "#")):
                                self.gazetteer[span_low].add(self.ent2id[etype])
                        i = j
                    else:
                        i += 1

        self.prior = (self.global_counts + 1.0) / np.sum(self.global_counts + 1.0)
        return self

    def transform(self, token_seqs):
        K = self.K
        E = len(self.ent_types)
        dim = 3 * K + 2 + (2 * E if self.is_bio else 0)
        total_toks = sum(len(s) for s in token_seqs)
        out = np.zeros((total_toks, dim), dtype=np.float64)
        sm = self.smoothing

        row = 0
        for toks in token_seqs:
            n = len(toks)
            lows = [w.lower() for w in toks]
            gaz_b = np.zeros((n, E), dtype=np.float64) if self.is_bio else None
            gaz_i = np.zeros((n, E), dtype=np.float64) if self.is_bio else None
            if self.is_bio and n > 0:
                for i in range(n):
                    for L in range(min(5, n - i), 0, -1):
                        etypes = self.gazetteer.get(tuple(lows[i : i + L]))
                        if etypes:
                            for eid in etypes:
                                gaz_b[i, eid] = 1.0
                                if L > 1:
                                    gaz_i[i + 1 : i + L, eid] = 1.0

            for i, w in enumerate(toks):
                wl = lows[i]
                wc = self.word_counts.get(w)
                if wc is not None:
                    tot = np.sum(wc)
                    # Center around self.prior so OOV tokens have 0.0 residual (no spurious 0.94 'O' bias!)
                    out[row, :K] = ((wc + sm * self.prior) / (tot + sm)) - self.prior
                    out[row, 3 * K] = math.log1p(tot) * 0.2
                else:
                    out[row, 3 * K] = -0.35  # explicit OOV indicator

                lc = self.low_counts.get(wl)
                if lc is not None:
                    ltot = np.sum(lc)
                    out[row, K : 2 * K] = ((lc + sm * self.prior) / (ltot + sm)) - self.prior
                    out[row, 3 * K + 1] = math.log1p(ltot) * 0.2
                else:
                    out[row, 3 * K + 1] = -0.35

                sc = self.suf3_counts.get(wl[-3:]) if len(wl) >= 3 else None
                if sc is not None:
                    stot = np.sum(sc)
                    out[row, 2 * K : 3 * K] = ((sc + 5.0 * self.prior) / (stot + 5.0)) - self.prior

                if self.is_bio and E > 0:
                    out[row, 3 * K + 2 : 3 * K + 2 + E] = gaz_b[i]
                    out[row, 3 * K + 2 + E : 3 * K + 2 + 2 * E] = gaz_i[i]
                row += 1
        return sparse.csr_matrix(out)


def extract_token_features(token_seqs, cluster_map, aux_tag_seqs=None):
    feats_gen = []
    for s_idx, toks in enumerate(token_seqs):
        n = len(toks)
        lows = [w.lower() for w in toks]
        shapes = [word_shape(w) for w in toks]
        cl_seq = [cluster_map.get(wl) for wl in lows]
        aux = aux_tag_seqs[s_idx] if aux_tag_seqs is not None else None

        for i in range(n):
            w = toks[i]
            wl = lows[i]
            sh_raw, sh_cmp = shapes[i]
            d = [
                "BIAS",
                f"w0={w}",
                f"l0={wl}",
                f"sh0={sh_raw}",
                f"sc0={sh_cmp}",
                f"len0={min(len(w), 12)}",
            ]
            cl0 = cl_seq[i]
            if cl0 is not None:
                d.append(f"c4_0={cl0[0]}")
                d.append(f"c8_0={cl0[1]}")
                d.append(f"c12_0={cl0[2]}")

            if aux is not None:
                p0, ck0 = aux[i]
                d.append(f"auxp0={p0}")
                d.append(f"auxck0={ck0}")
                if i >= 1:
                    d.append(f"auxp-10={aux[i-1][0]}_{p0}")
                    d.append(f"auxck-10={aux[i-1][1]}_{ck0}")
                if i + 1 < n:
                    d.append(f"auxp0+1={p0}_{aux[i+1][0]}")
                    d.append(f"auxck0+1={ck0}_{aux[i+1][1]}")

            L = len(wl)
            for k in (1, 2, 3, 4, 5):
                if L >= k:
                    d.append(f"p{k}={wl[:k]}")
                    d.append(f"s{k}={wl[-k:]}")

            if w[0].isupper():
                d.append("INITCAP")
                if i > 0:
                    d.append("MID_INITCAP")
            if w.isupper() and any(c.isalpha() for c in w):
                d.append("ALLCAP")
            if any(c.isupper() for c in w[1:]):
                d.append("INTERNAL_CAP")
            if any(c.isdigit() for c in w):
                d.append("HAS_DIGIT")
            if w.isdigit():
                d.append("ALL_DIGIT")
            if "-" in w:
                d.append("HAS_HYPH")
                parts = wl.split("-")
                if len(parts) >= 2:
                    d.append(f"hp0={parts[0][:6]}")
                    d.append(f"hp1={parts[-1][-6:]}")
            if "." in w:
                d.append("HAS_DOT")
            if w.startswith("@"):
                d.append("IS_AT_HANDLE")
            if w.startswith("#"):
                d.append("IS_HASHTAG")
            if wl.startswith(("http", "www.")) or "/" in w:
                d.append("IS_URL_LIKE")
            if i == 0:
                d.append("BOS")
            elif i == 1:
                d.append("POS_1")
            if i == n - 1:
                d.append("EOS")

            if i >= 1:
                wp1, lp1 = toks[i - 1], lows[i - 1]
                _, scp1 = shapes[i - 1]
                d.append(f"w-1={wp1}")
                d.append(f"l-1={lp1}")
                d.append(f"sc-1={scp1}")
                d.append(f"bg-10={lp1}_{wl}")
                d.append(f"cbg-10={wp1}_{w}")
                d.append(f"sbg-10={scp1}_{sh_cmp}")
                if cl_seq[i - 1] is not None:
                    d.append(f"c8-1={cl_seq[i-1][1]}")
                    if cl0 is not None:
                        d.append(f"cbg-10={cl_seq[i-1][1]}_{cl0[1]}")
            else:
                d.append("w-1=<BOS>")

            if i >= 2:
                lp2 = lows[i - 2]
                d.append(f"l-2={lp2}")
                d.append(f"tg-2-10={lp2}_{lows[i-1]}_{wl}")

            if i + 1 < n:
                wn1, ln1 = toks[i + 1], lows[i + 1]
                _, scn1 = shapes[i + 1]
                d.append(f"w+1={wn1}")
                d.append(f"l+1={ln1}")
                d.append(f"sc+1={scn1}")
                d.append(f"bg0+1={wl}_{ln1}")
                d.append(f"cbg0+1={w}_{wn1}")
                d.append(f"sbg0+1={sh_cmp}_{scn1}")
                if cl_seq[i + 1] is not None:
                    d.append(f"c8+1={cl_seq[i+1][1]}")
                    if cl0 is not None:
                        d.append(f"cbg0+1={cl0[1]}_{cl_seq[i+1][1]}")
            else:
                d.append("w+1=<EOS>")

            if i + 2 < n:
                ln2 = lows[i + 2]
                d.append(f"l+2={ln2}")
                d.append(f"tg0+1+2={wl}_{lows[i+1]}_{ln2}")

            if i >= 1 and i + 1 < n:
                d.append(f"surr={lows[i-1]}_{lows[i+1]}")
                d.append(f"surr_sc={shapes[i-1][1]}_{sh_cmp}_{shapes[i+1][1]}")

            feats_gen.append(d)
    return feats_gen


def solve_multiclass_ridge(X, y_flat, K, damp):
    sqrt_d = math.sqrt(damp)

    def _solve_k(k):
        yk = np.where(y_flat == k, 1.0, -1.0)
        return lsqr(X, yk, damp=sqrt_d, atol=1e-5, btol=1e-5, iter_lim=160)[0]

    with ThreadPoolExecutor(max_workers=min(K, 8)) as ex:
        cols = list(ex.map(_solve_k, range(K)))
    return np.column_stack(cols)


def build_stage2_context_features(token_seqs, stage1_emit):
    """
    Constructs Stage-2 structural stacking features from Stage-1 emissions:
    [emit(t-2), emit(t-1), emit(t), emit(t+1), emit(t+2), corpus_surface_mean_emit(w_t)]!
    """
    n_toks, K = stage1_emit.shape
    # Softmax-normalized probabilities + raw centered logits
    shifted = stage1_emit - np.max(stage1_emit, axis=1, keepdims=True)
    probs = np.exp(np.clip(shifted * 1.5, -20.0, 0.0))
    probs /= np.sum(probs, axis=1, keepdims=True)

    # Aggregate nonlocal surface-form posterior for capitalized / non-trivial tokens (>=3 chars) across batch
    surf_sum = collections.defaultdict(lambda: np.zeros(K, dtype=np.float64))
    surf_cnt = collections.Counter()
    off = 0
    for toks in token_seqs:
        for i, w in enumerate(toks):
            if len(w) >= 3 and (w[0].isupper() or w.startswith(("@", "#"))):
                # Prefer mid-sentence occurrences (less ambiguous than sentence-initial capitalization)
                wt = 2.0 if i > 0 else 0.7
                surf_sum[w] += wt * probs[off]
                surf_cnt[w] += wt
            off += 1

    out = np.zeros((n_toks, 7 * K), dtype=np.float64)
    off = 0
    for toks in token_seqs:
        n = len(toks)
        p_seg = probs[off : off + n]
        e_seg = stage1_emit[off : off + n]
        for i in range(n):
            row = off + i
            out[row, 0:K] = e_seg[i]
            out[row, K : 2 * K] = p_seg[i]
            if i >= 1:
                out[row, 2 * K : 3 * K] = p_seg[i - 1]
            if i >= 2:
                out[row, 3 * K : 4 * K] = p_seg[i - 2]
            if i + 1 < n:
                out[row, 4 * K : 5 * K] = p_seg[i + 1]
            if i + 2 < n:
                out[row, 5 * K : 6 * K] = p_seg[i + 2]
            w = toks[i]
            if surf_cnt[w] > 0:
                out[row, 6 * K : 7 * K] = surf_sum[w] / surf_cnt[w]
            else:
                out[row, 6 * K : 7 * K] = p_seg[i]
        off += n
    return sparse.csr_matrix(out)


class TwoStageStackedRidgeViterbiTagger:
    def __init__(self, tags, is_bio=False, n_hash=2**19):
        self.tags = list(tags)
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.K = len(self.tags)
        self.is_bio = is_bio
        self.hasher = FeatureHasher(n_features=n_hash, input_type="string", alternate_sign=False)
        self.o_idx = self.tag2id.get("O", -1)

    def _fit_transitions(self, tag_seqs, alpha=0.25):
        K = self.K
        start_c = np.zeros(K, dtype=np.float64)
        trans_c = np.zeros((K, K), dtype=np.float64)
        uni_c = np.zeros(K, dtype=np.float64)
        for tgs in tag_seqs:
            prev = None
            for tg in tgs:
                tid = self.tag2id[tg]
                uni_c[tid] += 1.0
                if prev is None:
                    start_c[tid] += 1.0
                else:
                    trans_c[prev, tid] += 1.0
                prev = tid

        allowed_start, allowed_trans = build_bio_mask(self.tags, self.is_bio)
        NEG_INF = -1e12
        log_prior = np.log((uni_c + 1.0) / np.sum(uni_c + 1.0))

        sm_s = start_c + alpha
        sm_s[~allowed_start] = 0.0
        self.allowed_start = allowed_start
        self.allowed_trans = allowed_trans
        self.log_start_pmi = np.where(allowed_start, np.log(np.maximum(sm_s, 1e-15) / np.sum(sm_s)) - log_prior, NEG_INF)
        self.log_trans_pmi = np.full((K, K), NEG_INF, dtype=np.float64)
        for i in range(K):
            row = trans_c[i] + alpha
            row[~allowed_trans[i]] = 0.0
            s = np.sum(row)
            if s > 0:
                for j in range(K):
                    if allowed_trans[i, j]:
                        self.log_trans_pmi[i, j] = math.log(max(row[j], 1e-15) / s) - log_prior[j]

    def fit(self, token_seqs, tag_seqs, aux_tr_seqs=None, damp1=3.0, damp2=6.0, trans_weight=0.25, o_bias=0.0):
        self.damp1 = damp1
        self.damp2 = damp2
        self.trans_weight = trans_weight
        self.o_bias = o_bias

        self._fit_transitions(tag_seqs)
        self.cluster_map_ = induce_svd_brown_clusters(token_seqs, k_dim=24)

        n_sents = len(token_seqs)
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        oof_lex_blocks = [None] * n_sents
        oof_stage1_blocks = [None] * n_sents

        X_hash_all = self.hasher.transform(extract_token_features(token_seqs, self.cluster_map_, aux_tr_seqs))
        sent_bounds = [0]
        for s in token_seqs:
            sent_bounds.append(sent_bounds[-1] + len(s))
        y_flat = np.array([self.tag2id[t] for seq in tag_seqs for t in seq], dtype=np.int64)

        # First compute 5-fold OOF lexicon priors
        for f_tr, f_va in kf.split(np.arange(n_sents)):
            lex = LexiconPriorExtractor(self.tags, is_bio=self.is_bio).fit(
                [token_seqs[i] for i in f_tr],
                [tag_seqs[i] for i in f_tr],
            )
            va_mat = lex.transform([token_seqs[i] for i in f_va])
            cur = 0
            for idx_s in f_va:
                L = len(token_seqs[idx_s])
                oof_lex_blocks[idx_s] = va_mat[cur : cur + L]
                cur += L

        self.full_lex_ = LexiconPriorExtractor(self.tags, is_bio=self.is_bio).fit(token_seqs, tag_seqs)
        X_lex_oof_dense = sparse.vstack(oof_lex_blocks, format="csr").toarray()
        # Closed-form lexicon feature dropout (35% word/lower lexicon masking) so context, affix, shape,
        # and PPMI-SVD cluster weights train at full strength for OOV / emerging entities!
        rng_drop = np.random.RandomState(42)
        drop_mask = rng_drop.rand(X_lex_oof_dense.shape[0]) < 0.35
        X_lex_oof_dense[drop_mask, : 2 * self.K] = 0.0
        X_lex_oof_dense[drop_mask, 3 * self.K : 3 * self.K + 2] = -0.35
        X_lex_oof = sparse.csr_matrix(X_lex_oof_dense)
        X_stage1 = sparse.hstack([X_hash_all, 1.4 * X_lex_oof], format="csr")

        # Cross-fit Stage-1 Closed-Form Ridge to get leak-free Stage-1 OOF emissions for Stage 2!
        for f_tr, f_va in kf.split(np.arange(n_sents)):
            tr_tok_idx = np.concatenate([np.arange(sent_bounds[i], sent_bounds[i + 1]) for i in f_tr])
            W1_fold = solve_multiclass_ridge(X_stage1[tr_tok_idx], y_flat[tr_tok_idx], self.K, damp1)
            for idx_s in f_va:
                b0, b1 = sent_bounds[idx_s], sent_bounds[idx_s + 1]
                oof_stage1_blocks[idx_s] = X_stage1[b0:b1] @ W1_fold

        self.W1_ = solve_multiclass_ridge(X_stage1, y_flat, self.K, damp1)

        oof_emit1 = np.vstack(oof_stage1_blocks)
        X_ctx2_oof = build_stage2_context_features(token_seqs, oof_emit1)
        X_stage2 = sparse.hstack([X_stage1, 1.35 * X_ctx2_oof], format="csr")
        self.W2_ = solve_multiclass_ridge(X_stage2, y_flat, self.K, damp2)
        return self

    def compute_stage2_emissions(self, token_seqs, aux_ev_seqs=None, lex_keep_prob=1.0):
        X_lex = self.full_lex_.transform(token_seqs)
        if lex_keep_prob < 1.0:
            Xd = X_lex.toarray()
            rng_m = np.random.RandomState(123)
            m = rng_m.rand(Xd.shape[0]) > lex_keep_prob
            Xd[m, : 2 * self.K] = 0.0
            Xd[m, 3 * self.K : 3 * self.K + 2] = -0.35
            X_lex = sparse.csr_matrix(Xd)
        X_hash = self.hasher.transform(extract_token_features(token_seqs, self.cluster_map_, aux_ev_seqs))
        X1 = sparse.hstack([X_hash, 1.4 * X_lex], format="csr")
        emit1 = X1 @ self.W1_
        X_ctx2 = build_stage2_context_features(token_seqs, emit1)
        X2 = sparse.hstack([X1, 1.35 * X_ctx2], format="csr")
        return 0.30 * emit1 + 0.70 * (X2 @ self.W2_)

    def decode(self, token_seqs, all_emit, trans_weight=None, o_bias=None):
        tw = self.trans_weight if trans_weight is None else trans_weight
        ob = self.o_bias if o_bias is None else o_bias
        K = self.K
        NEG_INF = -1e12

        start_sc = np.where(self.allowed_start, tw * self.log_start_pmi, NEG_INF)
        trans_sc = np.where(self.allowed_trans, tw * self.log_trans_pmi, NEG_INF)

        raw_emit = all_emit.copy()
        if self.is_bio and self.o_idx >= 0 and ob != 0.0:
            raw_emit[:, self.o_idx] += ob

        preds = []
        offset = 0
        for toks in token_seqs:
            n = len(toks)
            if n == 0:
                preds.append([])
                continue
            em = raw_emit[offset : offset + n]
            offset += n

            dp = np.empty((n, K), dtype=np.float64)
            bp = np.zeros((n, K), dtype=np.int32)
            dp[0] = start_sc + em[0]
            for t in range(1, n):
                scores = dp[t - 1][:, None] + trans_sc
                bp[t] = np.argmax(scores, axis=0)
                dp[t] = scores[bp[t], np.arange(K)] + em[t]

            path = [0] * n
            cur = int(np.argmax(dp[n - 1]))
            path[n - 1] = cur
            for t in range(n - 1, 0, -1):
                cur = int(bp[t, cur])
                path[t - 1] = cur
            preds.append([self.tags[i] for i in path])
        return preds


def fit_predict_aux_conll_pos_chunk(train_rows, eval_token_seqs):
    """
    Fits an exact closed-form Complement Naive Bayes auxiliary POS + Chunk predictor STRICTLY on conll2003
    train.jsonl (tokens -> pos_tags, chunk_tags) via 5-fold OOF (<1 second total!) and predicts purely from eval tokens.
    """
    X_tr = [r["tokens"] for r in train_rows]
    pos_tr = [[str(x) for x in r["pos_tags"]] for r in train_rows]
    chk_tr = [[str(x) for x in r["chunk_tags"]] for r in train_rows]

    pos_tags = sorted({p for seq in pos_tr for p in seq})
    chk_tags = sorted({c for seq in chk_tr for c in seq})
    hasher = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False)
    empty_cl = {}

    X_feat_tr = hasher.transform(extract_token_features(X_tr, empty_cl, None))
    X_feat_ev = hasher.transform(extract_token_features(eval_token_seqs, empty_cl, None))

    bounds = [0]
    for s in X_tr:
        bounds.append(bounds[-1] + len(s))

    p2i = {t: i for i, t in enumerate(pos_tags)}
    c2i = {t: i for i, t in enumerate(chk_tags)}
    yp = np.array([p2i[t] for seq in pos_tr for t in seq], dtype=np.int64)
    yc = np.array([c2i[t] for seq in chk_tr for t in seq], dtype=np.int64)

    oof_pos = [None] * len(X_tr)
    oof_chk = [None] * len(X_tr)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for f_tr, f_va in kf.split(np.arange(len(X_tr))):
        tr_idx = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in f_tr])
        clf_p = ComplementNB(alpha=0.25).fit(X_feat_tr[tr_idx], yp[tr_idx])
        clf_c = ComplementNB(alpha=0.25).fit(X_feat_tr[tr_idx], yc[tr_idx])
        for idx_s in f_va:
            b0, b1 = bounds[idx_s], bounds[idx_s + 1]
            oof_pos[idx_s] = [pos_tags[k] for k in clf_p.predict(X_feat_tr[b0:b1])]
            oof_chk[idx_s] = [chk_tags[k] for k in clf_c.predict(X_feat_tr[b0:b1])]

    ev_p_flat = ComplementNB(alpha=0.25).fit(X_feat_tr, yp).predict(X_feat_ev)
    ev_c_flat = ComplementNB(alpha=0.25).fit(X_feat_tr, yc).predict(X_feat_ev)

    aux_tr = [list(zip(oof_pos[i], oof_chk[i])) for i in range(len(X_tr))]
    aux_ev = []
    off = 0
    for s in eval_token_seqs:
        L = len(s)
        aux_ev.append([(pos_tags[ev_p_flat[off + k]], chk_tags[ev_c_flat[off + k]]) for k in range(L)])
        off += L
    return aux_tr, aux_ev


def run_ner(dataset):
    if common.result_exists(3, "sequence_labeling", dataset):
        return
    t0 = time.time()
    meta = common.load_metadata("sequence_labeling", dataset)
    tag_names = meta["label_schemas"]["ner_tags"]["names"]
    dpath = os.path.join(common.BENCHMARK_ROOT, "sequence_labeling", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    eval_rows = common.load_jsonl(os.path.join(dpath, "test.jsonl"))

    X_tr = [r["tokens"] for r in train_rows]
    Y_tr = [[tag_names[i] for i in r["ner_tags"]] for r in train_rows]
    # Strictly read ONLY "tokens" from eval_rows!
    X_ev = [r["tokens"] for r in eval_rows]
    Y_ev = [[tag_names[i] for i in r["ner_tags"]] for r in eval_rows]

    # Internal 90/10 train-dev split for decoding & regularization tuning
    cut = int(0.90 * len(train_rows))
    sub_rows_tr = train_rows[:cut]
    sub_X_tr, sub_Y_tr = X_tr[:cut], Y_tr[:cut]
    sub_X_dv, sub_Y_dv = X_tr[cut:], Y_tr[cut:]

    if dataset == "conll2003":
        aux_sub_tr, aux_sub_dv = fit_predict_aux_conll_pos_chunk(sub_rows_tr, sub_X_dv)
    else:
        aux_sub_tr, aux_sub_dv = None, None

    best_f1 = -1.0
    best_cfg = (3.5, 0.18, 0.0)
    dev_lex_keep = 0.45 if dataset == "wnut17" else 1.0
    ob_grid = [-0.65, -0.50, -0.38, -0.26, -0.15, -0.05, 0.0, 0.08, 0.16, 0.24]
    damp1 = 3.5
    dev_model = TwoStageStackedRidgeViterbiTagger(tag_names, is_bio=True).fit(
        sub_X_tr, sub_Y_tr, aux_tr_seqs=aux_sub_tr, damp1=damp1, damp2=damp1 * 2.0
    )
    dv_emit = dev_model.compute_stage2_emissions(sub_X_dv, aux_ev_seqs=aux_sub_dv, lex_keep_prob=dev_lex_keep)
    for tw in [0.08, 0.18, 0.32]:
        for ob in ob_grid:
            dv_preds = dev_model.decode(sub_X_dv, dv_emit, trans_weight=tw, o_bias=ob)
            f1 = common.eval_seq_ner(sub_Y_dv, dv_preds)["entity_f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_cfg = (damp1, tw, ob)
    print(f"  [{dataset} train-dev] Stage-2 best damp1={best_cfg[0]}, tw={best_cfg[1]}, o_bias={best_cfg[2]} (dev F1={best_f1:.2f})", flush=True)

    if dataset == "conll2003":
        aux_full_tr, aux_full_ev = fit_predict_aux_conll_pos_chunk(train_rows, X_ev)
    else:
        aux_full_tr, aux_full_ev = None, None

    final_model = TwoStageStackedRidgeViterbiTagger(tag_names, is_bio=True).fit(
        X_tr, Y_tr, aux_tr_seqs=aux_full_tr,
        damp1=best_cfg[0], damp2=best_cfg[0] * 2.0, trans_weight=best_cfg[1], o_bias=best_cfg[2]
    )
    ev_emit = final_model.compute_stage2_emissions(X_ev, aux_ev_seqs=aux_full_ev)
    preds = final_model.decode(X_ev, ev_emit)

    metrics = common.eval_seq_ner(Y_ev, preds)
    aux_note = " + Train-Induced Auxiliary POS/Chunk Predictor" if dataset == "conll2003" else ""
    common.save_result(
        iteration=3,
        category="sequence_labeling",
        dataset=dataset,
        method="PPMI-SVD Distributional Context Clusters + Two-Stage Stacked Closed-Form Ridge + Nonlocal Surface Consistency" + aux_note + " + BIO-PMI Viterbi",
        eval_split="test",
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_pos():
    if common.result_exists(3, "sequence_labeling", "ud_ewt_pos"):
        return
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sequence_labeling", "ud_ewt_pos")
    train_rows = [r for r in common.load_jsonl(os.path.join(dpath, "train.jsonl")) if r["tokens"]]
    eval_rows = [r for r in common.load_jsonl(os.path.join(dpath, "test.jsonl")) if r["tokens"]]

    X_tr = [r["tokens"] for r in train_rows]
    Y_tr = [r["upos"] for r in train_rows]
    X_ev = [r["tokens"] for r in eval_rows]
    Y_ev = [r["upos"] for r in eval_rows]
    tag_names = sorted({t for seq in Y_tr for t in seq})

    cut = int(0.90 * len(X_tr))
    sub_X_tr, sub_Y_tr = X_tr[:cut], Y_tr[:cut]
    sub_X_dv, sub_Y_dv = X_tr[cut:], Y_tr[cut:]

    best_acc = -1.0
    best_cfg = (2.0, 0.18)
    damp1 = 2.0
    dev_model = TwoStageStackedRidgeViterbiTagger(tag_names, is_bio=False).fit(
        sub_X_tr, sub_Y_tr, damp1=damp1, damp2=damp1 * 2.0
    )
    dv_emit = dev_model.compute_stage2_emissions(sub_X_dv)
    for tw in [0.08, 0.18, 0.30]:
        dv_preds = dev_model.decode(sub_X_dv, dv_emit, trans_weight=tw, o_bias=0.0)
        acc = common.eval_seq_pos(sub_Y_dv, dv_preds)["token_accuracy"]
        if acc > best_acc:
            best_acc = acc
            best_cfg = (damp1, tw)
    print(f"  [ud_ewt_pos train-dev] Stage-2 best damp1={best_cfg[0]}, tw={best_cfg[1]} (dev acc={best_acc:.2f}%)", flush=True)

    final_model = TwoStageStackedRidgeViterbiTagger(tag_names, is_bio=False).fit(
        X_tr, Y_tr, damp1=best_cfg[0], damp2=best_cfg[0] * 2.0, trans_weight=best_cfg[1], o_bias=0.0
    )
    ev_emit = final_model.compute_stage2_emissions(X_ev)
    preds = final_model.decode(X_ev, ev_emit)

    metrics = common.eval_seq_pos(Y_ev, preds)
    common.save_result(
        iteration=3,
        category="sequence_labeling",
        dataset="ud_ewt_pos",
        method="PPMI-SVD Distributional Context Clusters + Two-Stage Stacked Closed-Form Ridge + PMI-Transition Viterbi",
        eval_split="test",
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    run_ner("conll2003")
    run_pos()
    run_ner("wnut17")
