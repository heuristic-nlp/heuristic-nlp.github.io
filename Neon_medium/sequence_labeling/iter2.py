#!/usr/bin/env python3
"""Iter 2 (Sequence Labeling): Rich Context-Window Feature Hashing + Multi-output Ridge Emissions + BIO-Constrained Viterbi."""
import collections, re, sys, time
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_seq, save_hl_result

def shape_str(w):
    out = []
    for ch in w:
        if ch.isupper(): c = "X"
        elif ch.islower(): c = "x"
        elif ch.isdigit(): c = "d"
        else: c = ch
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out[:8])

def extract_token_features(toks, i):
    w = toks[i]
    wl = w.lower()
    L = len(toks)
    f = [
        f"w={w}", f"wl={wl}", f"sh={shape_str(w)}",
        f"len={min(len(w), 12)}",
        f"p1={wl[:1]}", f"p2={wl[:2]}", f"p3={wl[:3]}", f"p4={wl[:4]}",
        f"s1={wl[-1:]}", f"s2={wl[-2:]}", f"s3={wl[-3:]}", f"s4={wl[-4:]}",
    ]
    if w[0].isupper(): f.append("initcap")
    if w.isupper() and len(w) > 1: f.append("allcaps")
    if w.isdigit(): f.append("isdigit")
    if any(c.isdigit() for c in w): f.append("hasdigit")
    if "-" in w: f.append("hashyphen")
    if "." in w: f.append("hasdot")
    if w.startswith("@"): f.append("mention")
    if w.startswith("#"): f.append("hashtag")
    if wl.startswith("http") or "www." in wl: f.append("isurl")
    if i == 0: f.append("BOS")
    if i == L - 1: f.append("EOS")
    if i > 0 and w[0].isupper(): f.append("midcap")

    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < L:
            wj = toks[j]
            wjl = wj.lower()
            f.append(f"w{off}={wjl}")
            f.append(f"sh{off}={shape_str(wj)}")
            if wj[0].isupper(): f.append(f"cap{off}")
            if off in (-1, 1):
                f.append(f"raw{off}={wj}")
                f.append(f"s3_{off}={wjl[-3:]}")
        else:
            f.append(f"w{off}=<PAD>")

    w_prev = toks[i - 1].lower() if i > 0 else "<BOS>"
    w_next = toks[i + 1].lower() if i + 1 < L else "<EOS>"
    f.append(f"bg_l={w_prev}|{wl}")
    f.append(f"bg_r={wl}|{w_next}")
    f.append(f"surr={w_prev}|{w_next}")
    return f

def build_bio_mask(id2lbl):
    T = len(id2lbl)
    mask = np.zeros((T, T), dtype=np.float64)
    is_bio = any(l.startswith("B-") or l.startswith("I-") for l in id2lbl)
    if not is_bio:
        return mask
    for i, prev in enumerate(id2lbl):
        for j, cur in enumerate(id2lbl):
            if cur.startswith("I-"):
                etype = cur[2:]
                if prev not in (f"B-{etype}", f"I-{etype}"):
                    mask[i, j] = -1e9
    return mask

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

    tr_feats, tr_y = [], []
    init_cnt = np.ones(T, dtype=np.float64) * 0.5
    trans_cnt = np.ones((T, T), dtype=np.float64) * 0.5
    for toks, tags in tr_sents:
        prev = None
        for i, t in enumerate(tags):
            tid = lbl2id[t]
            tr_feats.append(extract_token_features(toks, i))
            tr_y.append(tid)
            if prev is None: init_cnt[tid] += 1.0
            else: trans_cnt[prev, tid] += 1.0
            prev = tid

    ev_feats = [extract_token_features(toks, i) for toks, _ in ev_sents for i in range(len(toks))]

    hasher = FeatureHasher(n_features=2**17, input_type="string", alternate_sign=False)
    X_tr = normalize(hasher.transform(tr_feats), norm=chr(108)+chr(50))
    X_ev = normalize(hasher.transform(ev_feats), norm=chr(108)+chr(50))

    Y_tr = np.zeros((len(tr_y), T), dtype=np.float32)
    Y_tr[np.arange(len(tr_y)), tr_y] = 1.0

    clf = Ridge(alpha=0.5, solver="lsqr", tol=1e-3)
    clf.fit(X_tr, Y_tr)
    emit_all = clf.predict(X_ev)

    # Viterbi combining Ridge emission scores + transition log-probs + BIO legality mask
    log_init = np.log(init_cnt / init_cnt.sum())
    log_trans = np.log(trans_cnt / trans_cnt.sum(axis=1, keepdims=True))
    bio_mask = build_bio_mask(id2lbl)
    trans_weight = 0.08 if name != "ud_ewt_pos" else 0.12
    trans_mat = trans_weight * log_trans + bio_mask

    pred_seqs, gold_seqs = [], []
    offset = 0
    for toks, g_tags in ev_sents:
        L = len(toks)
        em = emit_all[offset:offset + L]
        offset += L
        dp = np.full((L, T), -1e18, dtype=np.float64)
        bp = np.zeros((L, T), dtype=np.int32)
        dp[0] = em[0] + trans_weight * log_init
        # Forbid starting with I-
        for j, lbl in enumerate(id2lbl):
            if lbl.startswith("I-"):
                dp[0, j] = -1e9
        for i in range(1, L):
            scores = dp[i - 1][:, None] + trans_mat
            bp[i] = scores.argmax(axis=0)
            dp[i] = scores.max(axis=0) + em[i]
        best = int(dp[L - 1].argmax())
        path = [best]
        for i in range(L - 1, 0, -1):
            best = int(bp[i, best])
            path.append(best)
        path.reverse()
        pred_seqs.append([id2lbl[i] for i in path])
        gold_seqs.append(g_tags)

    metrics = evaluate_seq(gold_seqs, pred_seqs, name)
    save_hl_result(2, "sequence_labeling", name, "Context-Window FeatureHash + Multi-output Ridge + BIO-Viterbi", eval_split, len(tr_sents), len(ev_sents), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["conll2003", "ud_ewt_pos", "wnut17"]:
        run_dataset(ds)
