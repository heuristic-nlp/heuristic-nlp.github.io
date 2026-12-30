#!/usr/bin/env python3
"""Iter 1 (Sequence Labeling): First-order HMM + Orthographic Shape Fallback + Exact Viterbi (No NN, No GD)."""
import collections, math, re, sys, time
import numpy as np

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_seq, save_hl_result

def word_shape(w):
    if w.isdigit(): return "<NUM>"
    if re.match(r"^\d+[\.,:/-]\d+$", w): return "<NUM_PUNC>"
    if w.isupper() and len(w) > 1: return "<ALLCAPS>"
    if w[0].isupper(): return "<INITCAP>" + (w[-3:].lower() if len(w) > 4 else "")
    if any(c.isdigit() for c in w): return "<ALNUM>"
    if len(w) >= 4: return "<SUF:" + w[-3:].lower() + ">"
    return "<LOW>"

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, meta = load_task_splits("sequence_labeling", name)
    if name in ("conll2003", "wnut17"):
        id2lbl = meta["label_schemas"]["ner_tags"]["names"]
        tr_sents = [(r["tokens"], [id2lbl[i] for i in r["ner_tags"]]) for r in train_rows]
        ev_sents = [(r["tokens"], [id2lbl[i] for i in r["ner_tags"]]) for r in eval_rows]
    else:
        tr_sents = [(r["tokens"], r["upos"]) for r in train_rows]
        ev_sents = [(r["tokens"], r["upos"]) for r in eval_rows]
        id2lbl = sorted({t for _, tags in tr_sents for t in tags})

    lbl2id = {l: i for i, l in enumerate(id2lbl)}
    T = len(id2lbl)

    init_cnt = np.ones(T, dtype=np.float64) * 0.1
    trans_cnt = np.ones((T, T), dtype=np.float64) * 0.1
    tag_cnt = np.zeros(T, dtype=np.float64)
    emit_cnt = collections.defaultdict(lambda: np.zeros(T, dtype=np.float64))
    shape_cnt = collections.defaultdict(lambda: np.zeros(T, dtype=np.float64))

    for toks, tags in tr_sents:
        prev = None
        for w, t in zip(toks, tags):
            tid = lbl2id[t]
            tag_cnt[tid] += 1.0
            emit_cnt[w][tid] += 1.0
            shape_cnt[word_shape(w)][tid] += 1.0
            if prev is None:
                init_cnt[tid] += 1.0
            else:
                trans_cnt[prev, tid] += 1.0
            prev = tid

    log_init = np.log(init_cnt / init_cnt.sum())
    log_trans = np.log(trans_cnt / trans_cnt.sum(axis=1, keepdims=True))
    tag_denom = tag_cnt + 1.0
    prior_log = np.log((tag_cnt + 1.0) / (tag_cnt.sum() + T))

    def emit_logprob(w):
        if w in emit_cnt:
            return np.log((emit_cnt[w] + 1e-4) / tag_denom)
        sh = word_shape(w)
        if sh in shape_cnt:
            return np.log((shape_cnt[sh] + 1e-3) / tag_denom)
        return prior_log

    pred_seqs, gold_seqs = [], []
    for toks, g_tags in ev_sents:
        L = len(toks)
        dp = np.full((L, T), -1e18, dtype=np.float64)
        bp = np.zeros((L, T), dtype=np.int32)
        dp[0] = log_init + emit_logprob(toks[0])
        for i in range(1, L):
            em = emit_logprob(toks[i])
            scores = dp[i - 1][:, None] + log_trans
            bp[i] = scores.argmax(axis=0)
            dp[i] = scores.max(axis=0) + em
        best = int(dp[L - 1].argmax())
        path = [best]
        for i in range(L - 1, 0, -1):
            best = int(bp[i, best])
            path.append(best)
        path.reverse()
        pred_seqs.append([id2lbl[i] for i in path])
        gold_seqs.append(g_tags)

    metrics = evaluate_seq(gold_seqs, pred_seqs, name)
    save_hl_result(1, "sequence_labeling", name, "1st-order HMM + Shape OOV + Viterbi", eval_split, len(tr_sents), len(ev_sents), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["conll2003", "ud_ewt_pos", "wnut17"]:
        run_dataset(ds)
