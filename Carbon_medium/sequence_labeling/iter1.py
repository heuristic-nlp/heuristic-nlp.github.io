import collections
import math
import os
import re
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common


def word_signature(tok):
    if not tok:
        return "EMPTY"
    if tok.isdigit():
        return f"NUM_{min(len(tok), 4)}"
    if re.fullmatch(r"[\W_]+", tok):
        return f"PUNCT_{tok[:2]}"
    sig = []
    if tok[0].isupper():
        sig.append("INITCAP")
    if tok.isupper() and any(c.isalpha() for c in tok):
        sig.append("ALLCAP")
    elif any(c.isupper() for c in tok[1:]):
        sig.append("MIXCAP")
    if any(c.isdigit() for c in tok):
        sig.append("HASDIG")
    if "-" in tok:
        sig.append("HYPH")
    if tok.startswith("@"):
        sig.append("AT")
    if tok.startswith("#"):
        sig.append("HASH")
    if "http" in tok.lower() or "www." in tok.lower():
        sig.append("URL")
    suf3 = tok.lower()[-3:] if len(tok) >= 3 else tok.lower()
    return "|".join(sig) + f"::s3={suf3}"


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


class FirstOrderHMMTagger:
    def __init__(self, tags, is_bio=False, trans_alpha=0.1, emit_alpha=0.01, rare_thresh=2):
        self.tags = list(tags)
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.K = len(self.tags)
        self.is_bio = is_bio
        self.trans_alpha = trans_alpha
        self.emit_alpha = emit_alpha
        self.rare_thresh = rare_thresh

    def fit(self, token_seqs, tag_seqs):
        K = self.K
        start_counts = np.zeros(K, dtype=np.float64)
        trans_counts = np.zeros((K, K), dtype=np.float64)
        tag_counts = np.zeros(K, dtype=np.float64)

        word_freq = collections.Counter()
        for seq in token_seqs:
            word_freq.update(seq)

        word_tag_counts = collections.defaultdict(lambda: np.zeros(K, dtype=np.float64))
        sig_tag_counts = collections.defaultdict(lambda: np.zeros(K, dtype=np.float64))
        rare_tag_totals = np.zeros(K, dtype=np.float64)

        for toks, tgs in zip(token_seqs, tag_seqs):
            if not toks:
                continue
            prev_id = None
            for w, tg in zip(toks, tgs):
                tid = self.tag2id[tg]
                tag_counts[tid] += 1.0
                if prev_id is None:
                    start_counts[tid] += 1.0
                else:
                    trans_counts[prev_id, tid] += 1.0
                prev_id = tid

                if word_freq[w] > self.rare_thresh:
                    word_tag_counts[w][tid] += 1.0
                else:
                    # Rare words contribute both to exact word (if seen) and signature backoff
                    word_tag_counts[w][tid] += 1.0
                    sig = word_signature(w)
                    sig_tag_counts[sig][tid] += 1.0
                    rare_tag_totals[tid] += 1.0

        allowed_start, allowed_trans = build_bio_mask(self.tags, self.is_bio)
        NEG_INF = -1e12

        # Start log probs
        sm_start = start_counts + self.trans_alpha
        sm_start[~allowed_start] = 0.0
        self.log_start = np.where(allowed_start, np.log(np.maximum(sm_start, 1e-15) / np.sum(sm_start)), NEG_INF)

        # Transition log probs
        self.log_trans = np.full((K, K), NEG_INF, dtype=np.float64)
        for i in range(K):
            row = trans_counts[i] + self.trans_alpha
            row[~allowed_trans[i]] = 0.0
            s = np.sum(row)
            if s > 0:
                for j in range(K):
                    if allowed_trans[i, j]:
                        self.log_trans[i, j] = math.log(max(row[j], 1e-15) / s)

        # Emissions: P(w | y) and backoff P(sig | y)
        V_words = max(1, len(word_tag_counts))
        V_sigs = max(1, len(sig_tag_counts))
        self.tag_denom = tag_counts + self.emit_alpha * V_words
        self.rare_denom = rare_tag_totals + self.emit_alpha * V_sigs
        self.word_log_emit = {}
        for w, cnts in word_tag_counts.items():
            # Interpolate rare words with signature distribution
            if word_freq[w] > self.rare_thresh:
                self.word_log_emit[w] = np.log((cnts + self.emit_alpha) / self.tag_denom)
            else:
                sig = word_signature(w)
                p_word = (cnts + self.emit_alpha) / self.tag_denom
                p_sig = (sig_tag_counts[sig] + self.emit_alpha) / self.rare_denom
                self.word_log_emit[w] = np.log(0.5 * p_word + 0.5 * p_sig)

        self.sig_log_emit = {}
        for sig, cnts in sig_tag_counts.items():
            self.sig_log_emit[sig] = np.log((cnts + self.emit_alpha) / self.rare_denom)
        # Fallback OOV signature prior proportional to rare tag frequency
        rare_prior = (rare_tag_totals + 1.0) / np.sum(rare_tag_totals + 1.0)
        self.default_oov_emit = np.log(rare_prior / V_sigs)

    def decode_one(self, toks):
        n = len(toks)
        if n == 0:
            return []
        K = self.K
        dp = np.empty((n, K), dtype=np.float64)
        bp = np.zeros((n, K), dtype=np.int32)

        for t, w in enumerate(toks):
            emit = self.word_log_emit.get(w)
            if emit is None:
                sig = word_signature(w)
                emit = self.sig_log_emit.get(sig, self.default_oov_emit)
            if t == 0:
                dp[0] = self.log_start + emit
            else:
                scores = dp[t - 1][:, None] + self.log_trans
                bp[t] = np.argmax(scores, axis=0)
                dp[t] = scores[bp[t], np.arange(K)] + emit

        path = [0] * n
        cur = int(np.argmax(dp[n - 1]))
        path[n - 1] = cur
        for t in range(n - 1, 0, -1):
            cur = int(bp[t, cur])
            path[t - 1] = cur
        return [self.tags[i] for i in path]

    def predict(self, token_seqs):
        return [self.decode_one(seq) for seq in token_seqs]


def run_ner(dataset):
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

    model = FirstOrderHMMTagger(tag_names, is_bio=True)
    model.fit(X_tr, Y_tr)
    preds = model.predict(X_ev)

    metrics = common.eval_seq_ner(Y_ev, preds)
    common.save_result(
        iteration=1,
        category="sequence_labeling",
        dataset=dataset,
        method="First-Order BIO-Constrained HMM + Viterbi Decoding with Orthographic Suffix/Shape Smoothing",
        eval_split="test",
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_pos():
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sequence_labeling", "ud_ewt_pos")
    train_rows = [r for r in common.load_jsonl(os.path.join(dpath, "train.jsonl")) if r["tokens"]]
    eval_rows = [r for r in common.load_jsonl(os.path.join(dpath, "test.jsonl")) if r["tokens"]]

    X_tr = [r["tokens"] for r in train_rows]
    Y_tr = [r["upos"] for r in train_rows]
    X_ev = [r["tokens"] for r in eval_rows]
    Y_ev = [r["upos"] for r in eval_rows]

    tag_names = sorted({t for seq in Y_tr for t in seq})
    model = FirstOrderHMMTagger(tag_names, is_bio=False)
    model.fit(X_tr, Y_tr)
    preds = model.predict(X_ev)

    metrics = common.eval_seq_pos(Y_ev, preds)
    common.save_result(
        iteration=1,
        category="sequence_labeling",
        dataset="ud_ewt_pos",
        method="First-Order HMM + Viterbi Decoding with Orthographic Suffix/Shape Smoothing",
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
