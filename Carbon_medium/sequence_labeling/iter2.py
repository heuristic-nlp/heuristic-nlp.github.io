import collections
import math
import os
import re
import sys
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import KFold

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


class LexiconPriorExtractor:
    """Computes word, lowercase, and multi-token entity gazetteer priors strictly from training folds."""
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
        self.gazetteer = collections.defaultdict(set)  # tuple(lowercased tokens) -> set of ent_id

        for toks, tgs in zip(token_seqs, tag_seqs):
            n = len(toks)
            for w, tg in zip(toks, tgs):
                tid = self.tag2id[tg]
                self.global_counts[tid] += 1.0
                self.word_counts[w][tid] += 1.0
                self.low_counts[w.lower()][tid] += 1.0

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
                            # Avoid adding single common lowercase words that are >70% O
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
        dim = 2 * K + 2 + (2 * E if self.is_bio else 0)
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
                        key = tuple(lows[i : i + L])
                        etypes = self.gazetteer.get(key)
                        if etypes:
                            for eid in etypes:
                                gaz_b[i, eid] = 1.0
                                if L > 1:
                                    gaz_i[i + 1 : i + L, eid] = 1.0

            for i, w in enumerate(toks):
                wc = self.word_counts.get(w)
                if wc is not None:
                    tot = np.sum(wc)
                    out[row, :K] = (wc + sm * self.prior) / (tot + sm)
                    out[row, 2 * K] = math.log1p(tot) * 0.2
                else:
                    out[row, :K] = self.prior

                lc = self.low_counts.get(lows[i])
                if lc is not None:
                    ltot = np.sum(lc)
                    out[row, K : 2 * K] = (lc + sm * self.prior) / (ltot + sm)
                    out[row, 2 * K + 1] = math.log1p(ltot) * 0.2
                else:
                    out[row, K : 2 * K] = self.prior

                if self.is_bio and E > 0:
                    out[row, 2 * K + 2 : 2 * K + 2 + E] = gaz_b[i]
                    out[row, 2 * K + 2 + E : 2 * K + 2 + 2 * E] = gaz_i[i]
                row += 1
        return sparse.csr_matrix(out)


def extract_token_feature_dicts(token_seqs):
    # Precompute document/corpus casing cues per sentence
    feats_gen = []
    for toks in token_seqs:
        n = len(toks)
        lows = [w.lower() for w in toks]
        shapes = [word_shape(w) for w in toks]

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
            # Prefixes & suffixes 1..4
            L = len(wl)
            for k in (1, 2, 3, 4):
                if L >= k:
                    d.append(f"p{k}={wl[:k]}")
                    d.append(f"s{k}={wl[-k:]}")

            # Orthographic flags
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

            # Context window [-2, -1, +1, +2]
            if i >= 1:
                wp1, lp1 = toks[i - 1], lows[i - 1]
                _, scp1 = shapes[i - 1]
                d.append(f"w-1={wp1}")
                d.append(f"l-1={lp1}")
                d.append(f"sc-1={scp1}")
                d.append(f"bg-10={lp1}_{wl}")
                d.append(f"cbg-10={wp1}_{w}")
                d.append(f"sbg-10={scp1}_{sh_cmp}")
                if len(lp1) >= 3:
                    d.append(f"s3-1={lp1[-3:]}")
            else:
                d.append("w-1=<BOS>")

            if i >= 2:
                lp2 = lows[i - 2]
                _, scp2 = shapes[i - 2]
                d.append(f"l-2={lp2}")
                d.append(f"sc-2={scp2}")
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
                if len(ln1) >= 3:
                    d.append(f"s3+1={ln1[-3:]}")
            else:
                d.append("w+1=<EOS>")

            if i + 2 < n:
                ln2 = lows[i + 2]
                _, scn2 = shapes[i + 2]
                d.append(f"l+2={ln2}")
                d.append(f"sc+2={scn2}")

            if i >= 1 and i + 1 < n:
                d.append(f"surr={lows[i-1]}_{lows[i+1]}")
                d.append(f"surr_sc={shapes[i-1][1]}_{sh_cmp}_{shapes[i+1][1]}")

            feats_gen.append(d)
    return feats_gen


class StructuredRidgeViterbiTagger:
    def __init__(self, tags, is_bio=False, n_hash=2**19, damp=3.0, trans_weight=0.35, o_bias=0.0):
        self.tags = list(tags)
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.K = len(self.tags)
        self.is_bio = is_bio
        self.hasher = FeatureHasher(n_features=n_hash, input_type="string", alternate_sign=False)
        self.damp = damp
        self.trans_weight = trans_weight
        self.o_bias = o_bias
        self.o_idx = self.tag2id.get("O", -1)

    def _build_transitions(self, tag_seqs, alpha=0.25):
        K = self.K
        start_c = np.zeros(K, dtype=np.float64)
        trans_c = np.zeros((K, K), dtype=np.float64)
        uni_c = np.zeros(K, dtype=np.float64)
        for tgs in tag_seqs:
            if not tgs:
                continue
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

        # Pointwise mutual information style transition log(P(y_t | y_{t-1}) / P(y_t))
        # because discriminative emission scores already model P(y_t | x)!
        log_prior = np.log((uni_c + 1.0) / np.sum(uni_c + 1.0))

        sm_s = start_c + alpha
        sm_s[~allowed_start] = 0.0
        log_p_start = np.where(allowed_start, np.log(np.maximum(sm_s, 1e-15) / np.sum(sm_s)) - log_prior, NEG_INF)
        self.allowed_start = allowed_start
        self.allowed_trans = allowed_trans
        self.log_start_pmi = log_p_start

        self.log_trans_pmi = np.full((K, K), NEG_INF, dtype=np.float64)
        for i in range(K):
            row = trans_c[i] + alpha
            row[~allowed_trans[i]] = 0.0
            s = np.sum(row)
            if s > 0:
                for j in range(K):
                    if allowed_trans[i, j]:
                        self.log_trans_pmi[i, j] = math.log(max(row[j], 1e-15) / s) - log_prior[j]

    def _compute_oof_lexicon(self, token_seqs, tag_seqs, n_splits=5):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        n_sents = len(token_seqs)
        sent_offsets = [0]
        for s in token_seqs:
            sent_offsets.append(sent_offsets[-1] + len(s))

        oof_blocks = [None] * n_sents
        for tr_idx, va_idx in kf.split(np.arange(n_sents)):
            lex = LexiconPriorExtractor(self.tags, is_bio=self.is_bio).fit(
                [token_seqs[i] for i in tr_idx],
                [tag_seqs[i] for i in tr_idx],
            )
            va_toks = [token_seqs[i] for i in va_idx]
            va_mat = lex.transform(va_toks)
            cur = 0
            for idx_s in va_idx:
                L = len(token_seqs[idx_s])
                oof_blocks[idx_s] = va_mat[cur : cur + L]
                cur += L

        self.full_lex_ = LexiconPriorExtractor(self.tags, is_bio=self.is_bio).fit(token_seqs, tag_seqs)
        return sparse.vstack(oof_blocks, format="csr")

    def fit_matrices(self, token_seqs, tag_seqs):
        self._build_transitions(tag_seqs)
        X_lex = self._compute_oof_lexicon(token_seqs, tag_seqs, n_splits=5)
        X_hash = self.hasher.transform(extract_token_feature_dicts(token_seqs))
        X = sparse.hstack([X_hash, 1.5 * X_lex], format="csr")
        y_flat = np.array([self.tag2id[t] for seq in tag_seqs for t in seq], dtype=np.int64)
        return X, y_flat

    def solve_weights(self, X, y_flat, damp):
        self.damp = damp
        K = self.K
        sqrt_d = math.sqrt(damp)

        def _solve_k(k):
            yk = np.where(y_flat == k, 1.0, -1.0)
            return lsqr(X, yk, damp=sqrt_d, atol=1e-6, btol=1e-6, iter_lim=250)[0]

        with ThreadPoolExecutor(max_workers=min(K, 8)) as ex:
            cols = list(ex.map(_solve_k, range(K)))
        self.W_ = np.column_stack(cols)
        return self

    def fit(self, token_seqs, tag_seqs):
        X, y_flat = self.fit_matrices(token_seqs, tag_seqs)
        self.solve_weights(X, y_flat, self.damp)
        return self

    def compute_emissions(self, token_seqs):
        X_lex = self.full_lex_.transform(token_seqs)
        X_hash = self.hasher.transform(extract_token_feature_dicts(token_seqs))
        X = sparse.hstack([X_hash, 1.5 * X_lex], format="csr")
        return X @ self.W_

    def decode_from_emissions(self, token_seqs, all_emit, trans_weight=None, o_bias=None, doc_boundaries=True):
        tw = self.trans_weight if trans_weight is None else trans_weight
        ob = self.o_bias if o_bias is None else o_bias
        K = self.K
        NEG_INF = -1e12

        start_sc = np.where(self.allowed_start, tw * self.log_start_pmi, NEG_INF)
        trans_sc = np.where(self.allowed_trans, tw * self.log_trans_pmi, NEG_INF)

        preds = []
        offset = 0

        # Pass 1: standard sentence Viterbi + collect high-confidence surface-form entity mentions for document/batch consistency
        raw_emit = all_emit.copy()
        if self.is_bio and self.o_idx >= 0 and ob != 0.0:
            raw_emit[:, self.o_idx] += ob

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

    def predict(self, token_seqs):
        all_emit = self.compute_emissions(token_seqs)
        return self.decode_from_emissions(token_seqs, all_emit)


def run_ner(dataset):
    if common.result_exists(2, "sequence_labeling", dataset):
        return
    t0 = time.time()
    meta = common.load_metadata("sequence_labeling", dataset)
    tag_names = meta["label_schemas"]["ner_tags"]["names"]
    dpath = os.path.join(common.BENCHMARK_ROOT, "sequence_labeling", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    eval_rows = common.load_jsonl(os.path.join(dpath, "test.jsonl"))

    X_tr = [r["tokens"] for r in train_rows]
    Y_tr = [[tag_names[i] for i in r["ner_tags"]] for r in train_rows]
    X_ev = [r["tokens"] for r in eval_rows]
    Y_ev = [[tag_names[i] for i in r["ner_tags"]] for r in eval_rows]

    # Carve internal 90/10 split strictly from train.jsonl to tune damp, trans_weight, and non-O threshold o_bias
    cut = int(0.90 * len(X_tr))
    sub_X_tr, sub_Y_tr = X_tr[:cut], Y_tr[:cut]
    sub_X_dv, sub_Y_dv = X_tr[cut:], Y_tr[cut:]

    dev_model = StructuredRidgeViterbiTagger(tag_names, is_bio=True)
    X_mat, y_flat = dev_model.fit_matrices(sub_X_tr, sub_Y_tr)

    best_f1 = -1.0
    best_cfg = (3.0, 0.25, 0.0)
    for damp in [1.5, 3.5, 8.0]:
        dev_model.solve_weights(X_mat, y_flat, damp)
        dv_emit = dev_model.compute_emissions(sub_X_dv)
        for tw in [0.15, 0.30, 0.50]:
            for ob in [-0.35, -0.20, -0.10, 0.0, 0.10]:
                dv_preds = dev_model.decode_from_emissions(sub_X_dv, dv_emit, trans_weight=tw, o_bias=ob)
                f1 = common.eval_seq_ner(sub_Y_dv, dv_preds)["entity_f1"]
                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = (damp, tw, ob)
    print(f"  [{dataset} train-dev] best damp={best_cfg[0]}, tw={best_cfg[1]}, o_bias={best_cfg[2]} (dev F1={best_f1:.2f})")

    # Fit on 100% of train.jsonl and evaluate once on official test.jsonl
    final_model = StructuredRidgeViterbiTagger(
        tag_names, is_bio=True, damp=best_cfg[0], trans_weight=best_cfg[1], o_bias=best_cfg[2]
    ).fit(X_tr, Y_tr)
    preds = final_model.predict(X_ev)

    metrics = common.eval_seq_ner(Y_ev, preds)
    common.save_result(
        iteration=2,
        category="sequence_labeling",
        dataset=dataset,
        method="Out-of-Fold Gazetteer/Lexicon + Contextual Affix/Shape Closed-Form Ridge + BIO-PMI Viterbi Decoder",
        eval_split="test",
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_pos():
    if common.result_exists(2, "sequence_labeling", "ud_ewt_pos"):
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

    dev_model = StructuredRidgeViterbiTagger(tag_names, is_bio=False)
    X_mat, y_flat = dev_model.fit_matrices(sub_X_tr, sub_Y_tr)

    best_acc = -1.0
    best_cfg = (2.5, 0.25)
    for damp in [1.0, 2.5, 6.0]:
        dev_model.solve_weights(X_mat, y_flat, damp)
        dv_emit = dev_model.compute_emissions(sub_X_dv)
        for tw in [0.10, 0.25, 0.45]:
            dv_preds = dev_model.decode_from_emissions(sub_X_dv, dv_emit, trans_weight=tw, o_bias=0.0)
            acc = common.eval_seq_pos(sub_Y_dv, dv_preds)["token_accuracy"]
            if acc > best_acc:
                best_acc = acc
                best_cfg = (damp, tw)
    print(f"  [ud_ewt_pos train-dev] best damp={best_cfg[0]}, tw={best_cfg[1]} (dev acc={best_acc:.2f}%)")

    final_model = StructuredRidgeViterbiTagger(
        tag_names, is_bio=False, damp=best_cfg[0], trans_weight=best_cfg[1], o_bias=0.0
    ).fit(X_tr, Y_tr)
    preds = final_model.predict(X_ev)

    metrics = common.eval_seq_pos(Y_ev, preds)
    common.save_result(
        iteration=2,
        category="sequence_labeling",
        dataset="ud_ewt_pos",
        method="Out-of-Fold Lexicon + Contextual Affix/Shape Closed-Form Ridge + PMI-Transition Viterbi Decoder",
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
