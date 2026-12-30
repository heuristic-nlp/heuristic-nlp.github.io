#!/usr/bin/env python3
"""Iter 3 (Sequence Labeling): Two-Stage Stacked Ridge Emissions (OOF Tag Context) + Train Gazetteer + Dev-Tuned BIO-Viterbi."""
import collections, sys, time
import numpy as np
from scipy.sparse import hstack, csr_matrix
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

def extract_token_features(toks, i, gaz_exact=None, gaz_lower=None):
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

    # Context window +-2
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
                f.append(f"p3_{off}={wjl[:3]}")
        else:
            f.append(f"w{off}=<PAD>")

    w_prev = toks[i - 1].lower() if i > 0 else "<BOS>"
    w_next = toks[i + 1].lower() if i + 1 < L else "<EOS>"
    f.append(f"bg_l={w_prev}|{wl}")
    f.append(f"bg_r={wl}|{w_next}")
    f.append(f"surr={w_prev}|{w_next}")
    f.append(f"sh_bg={shape_str(toks[i-1]) if i>0 else 'BOS'}|{shape_str(w)}|{shape_str(toks[i+1]) if i+1<L else 'EOS'}")

    # Train-only multi-word gazetteer match (length 1-3)
    if gaz_exact:
        for span_l in (1, 2, 3):
            if i + span_l <= L:
                ph = " ".join(toks[i:i+span_l])
                if ph in gaz_exact:
                    f.append(f"gaz_b_{span_l}={gaz_exact[ph]}")
                phl = ph.lower()
                if phl in gaz_lower:
                    f.append(f"gaz_bl_{span_l}={gaz_lower[phl]}")
            if i - span_l + 1 >= 0 and span_l > 1:
                ph = " ".join(toks[i-span_l+1:i+1])
                if ph in gaz_exact:
                    f.append(f"gaz_e_{span_l}={gaz_exact[ph]}")
    return f

def build_gazetteer(sents):
    # Extract train-only entity phrases appearing >= 2 times
    ex_cnt = collections.defaultdict(collections.Counter)
    lo_cnt = collections.defaultdict(collections.Counter)
    for toks, tags in sents:
        i = 0
        while i < len(toks):
            t = tags[i]
            if t.startswith("B-"):
                et = t[2:]
                j = i + 1
                while j < len(toks) and tags[j] == f"I-{et}":
                    j += 1
                ph = " ".join(toks[i:j])
                ex_cnt[ph][et] += 1
                lo_cnt[ph.lower()][et] += 1
                i = j
            else:
                i += 1
    gaz_ex = {ph: ctr.most_common(1)[0][0] for ph, ctr in ex_cnt.items() if sum(ctr.values()) >= 2}
    gaz_lo = {ph: ctr.most_common(1)[0][0] for ph, ctr in lo_cnt.items() if sum(ctr.values()) >= 3}
    return gaz_ex, gaz_lo

def build_bio_mask(id2lbl):
    T = len(id2lbl)
    mask = np.zeros((T, T), dtype=np.float64)
    if not any(l.startswith("B-") or l.startswith("I-") for l in id2lbl):
        return mask
    for i, prev in enumerate(id2lbl):
        for j, cur in enumerate(id2lbl):
            if cur.startswith("I-"):
                et = cur[2:]
                if prev not in (f"B-{et}", f"I-{et}"):
                    mask[i, j] = -1e9
    return mask

def build_stage2_context(scores_all, sent_lens, T):
    # For each token i, stack Stage-1 scores of [i-2, i-1, i, i+1, i+2] -> 5*T features
    N = scores_all.shape[0]
    ctx = np.zeros((N, 5 * T), dtype=np.float32)
    off = 0
    for L in sent_lens:
        sc = scores_all[off:off + L]
        ctx[off:off + L, 2*T:3*T] = sc
        if L > 1:
            ctx[off + 1:off + L, 1*T:2*T] = sc[:-1]
            ctx[off:off + L - 1, 3*T:4*T] = sc[1:]
        if L > 2:
            ctx[off + 2:off + L, 0:T] = sc[:-2]
            ctx[off:off + L - 2, 4*T:5*T] = sc[2:]
        off += L
    return csr_matrix(ctx)

def viterbi_decode(emit_all, sents, id2lbl, log_init, log_trans, bio_mask, trans_w):
    T = len(id2lbl)
    trans_mat = trans_w * log_trans + bio_mask
    pred_seqs = []
    off = 0
    for toks, _ in sents:
        L = len(toks)
        em = emit_all[off:off + L]
        off += L
        dp = np.full((L, T), -1e18, dtype=np.float64)
        bp = np.zeros((L, T), dtype=np.int32)
        dp[0] = em[0] + trans_w * log_init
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
    return pred_seqs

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
    is_ner = name in ("conll2003", "wnut17")

    # Build train-only gazetteer using 4-fold OOF for train features (prevents train leakage!)
    K = 4
    hasher = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False)
    tr_lens = [len(toks) for toks, _ in tr_sents]
    ev_lens = [len(toks) for toks, _ in ev_sents]

    tr_y = np.array([lbl2id[t] for _, tags in tr_sents for t in tags], dtype=np.int32)
    Y_tr = np.zeros((len(tr_y), T), dtype=np.float32)
    Y_tr[np.arange(len(tr_y)), tr_y] = 1.0

    # Assign each sentence to a fold for OOF Stage-1 predictions
    fold_of_sent = [i % K for i in range(len(tr_sents))]
    sent_offsets = np.cumsum([0] + tr_lens)

    # Extract OOF-gazetteer features for train
    tr_feats = [None] * len(tr_y)
    for k in range(K):
        other_sents = [tr_sents[i] for i in range(len(tr_sents)) if fold_of_sent[i] != k]
        g_ex, g_lo = build_gazetteer(other_sents) if is_ner else (None, None)
        for i in range(len(tr_sents)):
            if fold_of_sent[i] == k:
                toks = tr_sents[i][0]
                base = sent_offsets[i]
                for j in range(len(toks)):
                    tr_feats[base + j] = extract_token_features(toks, j, g_ex, g_lo)

    X_tr = normalize(hasher.transform(tr_feats), norm="l2")

    # Full-train gazetteer for eval
    g_ex_full, g_lo_full = build_gazetteer(tr_sents) if is_ner else (None, None)
    ev_feats = [extract_token_features(toks, j, g_ex_full, g_lo_full) for toks, _ in ev_sents for j in range(len(toks))]
    X_ev = normalize(hasher.transform(ev_feats), norm="l2")

    # 4-fold OOF Stage-1 predictions on train
    oof_s1 = np.zeros((len(tr_y), T), dtype=np.float32)
    tok_fold = np.concatenate([np.full(L, fold_of_sent[i], dtype=np.int32) for i, L in enumerate(tr_lens)])
    for k in range(K):
        tr_mask = (tok_fold != k)
        va_mask = (tok_fold == k)
        c1 = Ridge(alpha=0.5, solver="lsqr", tol=1e-3)
        c1.fit(X_tr[tr_mask], Y_tr[tr_mask])
        oof_s1[va_mask] = c1.predict(X_tr[va_mask])

    # Full Stage-1 model for eval
    c1_full = Ridge(alpha=0.5, solver="lsqr", tol=1e-3)
    c1_full.fit(X_tr, Y_tr)
    ev_s1 = c1_full.predict(X_ev)

    # Stage-2 Stacked Ridge: combines X + [s1(i-2)..s1(i+2)] (bidirectional tag-context!)
    C_tr = build_stage2_context(oof_s1, tr_lens, T)
    C_ev = build_stage2_context(ev_s1, ev_lens, T)
    X2_tr = hstack([X_tr, C_tr * 0.6]).tocsr()
    X2_ev = hstack([X_ev, C_ev * 0.6]).tocsr()

    # Transition counts from train
    init_cnt = np.ones(T, dtype=np.float64) * 0.5
    trans_cnt = np.ones((T, T), dtype=np.float64) * 0.5
    for _, tags in tr_sents:
        prev = None
        for t in tags:
            tid = lbl2id[t]
            if prev is None: init_cnt[tid] += 1.0
            else: trans_cnt[prev, tid] += 1.0
            prev = tid
    log_init = np.log(init_cnt / init_cnt.sum())
    log_trans = np.log(trans_cnt / trans_cnt.sum(axis=1, keepdims=True))
    bio_mask = build_bio_mask(id2lbl)

    # Tune trans_w strictly on internal fold 0!
    f0_mask = (tok_fold == 0)
    f0_sents = [tr_sents[i] for i in range(len(tr_sents)) if fold_of_sent[i] == 0]
    f0_golds = [tags for _, tags in f0_sents]
    c2_dev = Ridge(alpha=0.8, solver="lsqr", tol=1e-3)
    c2_dev.fit(X2_tr[~f0_mask], Y_tr[~f0_mask])
    f0_em = c2_dev.predict(X2_tr[f0_mask])

    best_tw, best_dev_sc = 0.08, -1.0
    for tw in (0.02, 0.05, 0.10, 0.18):
        p0 = viterbi_decode(f0_em, f0_sents, id2lbl, log_init, log_trans, bio_mask, tw)
        m0 = evaluate_seq(f0_golds, p0, name)
        sc = m0["entity_f1"] if is_ner else m0["token_accuracy"]
        if sc > best_dev_sc:
            best_dev_sc = sc
            best_tw = tw

    # Final Stage-2 model on 100% of train
    c2_full = Ridge(alpha=0.8, solver="lsqr", tol=1e-3)
    c2_full.fit(X2_tr, Y_tr)
    ev_em = c2_full.predict(X2_ev)

    pred_seqs = viterbi_decode(ev_em, ev_sents, id2lbl, log_init, log_trans, bio_mask, best_tw)
    gold_seqs = [tags for _, tags in ev_sents]
    metrics = evaluate_seq(gold_seqs, pred_seqs, name)
    save_hl_result(3, "sequence_labeling", name, "2-Stage Stacked Ridge (OOF Tag-Ctx) + Train Gazetteer + Dev-Tuned BIO-Viterbi", eval_split, len(tr_sents), len(ev_sents), metrics, time.time() - t0, notes=f"dev_tw={best_tw}, dev_sc={best_dev_sc:.4f}")

if __name__ == "__main__":
    for ds in ["conll2003", "ud_ewt_pos", "wnut17"]:
        run_dataset(ds)
