import math
import sys
import time
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge
from seqeval.metrics import f1_score as seqeval_f1
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_json, load_jsonl, save_result


def shape(w):
    out = []
    for c in w:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)


def cshape(w):
    s = shape(w)
    res = []
    for c in s:
        if res and res[-1] == c:
            continue
        res.append(c)
    return "".join(res)


def extract_sent_feats(toks):
    L = len(toks)
    lws = [w.lower() for w in toks]
    shs = [shape(w) for w in toks]
    cshs = [cshape(w) for w in toks]
    cap_elsewhere = {lws[i] for i in range(1, L) if toks[i] and toks[i][0].isupper()}
    feats_list = []
    for i in range(L):
        w = toks[i]
        wl = lws[i]
        d = [
            f"W={w}",
            f"WL={wl}",
            f"SH={shs[i]}",
            f"CSH={cshs[i]}",
            f"LEN={min(len(w), 12)}",
            f"BOS={int(i == 0)}",
            f"EOS={int(i == L - 1)}",
            f"CAP={int(bool(w) and w[0].isupper())}",
            f"TITLE_MID={int(i > 0 and bool(w) and w[0].isupper())}",
            f"ALLC={int(w.isupper() and len(w) > 1)}",
            f"DIG={int(any(c.isdigit() for c in w))}",
            f"ALLDIG={int(w.isdigit())}",
            f"HYP={int('-' in w)}",
            f"CAP_SENT={int(wl in cap_elsewhere)}",
            f"PUNCT={int(not any(c.isalnum() for c in w))}",
        ]
        for k in (1, 2, 3, 4):
            if len(wl) >= k:
                d.append(f"S{k}={wl[-k:]}")
                d.append(f"P{k}={wl[:k]}")
        pw = lws[i - 1] if i > 0 else "<BOS>"
        pr = toks[i - 1] if i > 0 else "<BOS>"
        psh = cshs[i - 1] if i > 0 else "<BOS>"
        nw = lws[i + 1] if i + 1 < L else "<EOS>"
        nr = toks[i + 1] if i + 1 < L else "<EOS>"
        nsh = cshs[i + 1] if i + 1 < L else "<EOS>"
        p2w = lws[i - 2] if i > 1 else "<BOS2>"
        n2w = lws[i + 2] if i + 2 < L else "<EOS2>"
        d.extend([
            f"PW={pw}", f"PR={pr}", f"PSH={psh}",
            f"NW={nw}", f"NR={nr}", f"NSH={nsh}",
            f"P2W={p2w}", f"N2W={n2w}",
            f"BG_P={pw}_{wl}",
            f"BG_N={wl}_{nw}",
            f"BG_PN={pw}_{nw}",
            f"SH_TRI={psh}_{cshs[i]}_{nsh}",
        ])
        feats_list.append(d)
    return feats_list


def build_transitions(tag_seqs, tags, is_bio=False, alpha=0.5):
    T = len(tags)
    t2i = {t: i for i, t in enumerate(tags)}
    trans = np.full((T, T), alpha, dtype=np.float64)
    start = np.full(T, alpha, dtype=np.float64)
    end = np.full(T, alpha, dtype=np.float64)
    for seq in tag_seqs:
        if not seq:
            continue
        start[t2i[seq[0]]] += 1.0
        end[t2i[seq[-1]]] += 1.0
        for i in range(1, len(seq)):
            trans[t2i[seq[i - 1]], t2i[seq[i]]] += 1.0
    start_lp = np.log(start / start.sum())
    end_lp = np.log(end / end.sum())
    trans_lp = np.log(trans / trans.sum(axis=1, keepdims=True))
    valid = np.ones((T, T), dtype=bool)
    valid_start = np.ones(T, dtype=bool)
    if is_bio:
        for j, t2 in enumerate(tags):
            if t2.startswith("I-"):
                valid_start[j] = False
                ent = t2[2:]
                for i, t1 in enumerate(tags):
                    if not (t1 == f"B-{ent}" or t1 == f"I-{ent}"):
                        valid[i, j] = False
    return start_lp, end_lp, trans_lp, valid, valid_start


def viterbi_decode(emit_mat, start_lp, end_lp, trans_lp, valid, valid_start, tags, trans_scale=0.05):
    L, T = emit_mat.shape
    dp = emit_mat[0].copy() + trans_scale * start_lp
    dp[~valid_start] = -1e18
    bp = np.zeros((L, T), dtype=np.int32)
    t_mat = trans_scale * trans_lp
    if not np.all(valid):
        t_mat = np.where(valid, t_mat, -1e9)
    for pos in range(1, L):
        scores = dp[:, None] + t_mat
        bp[pos] = np.argmax(scores, axis=0)
        dp = scores[bp[pos], np.arange(T)] + emit_mat[pos]
    last = int(np.argmax(dp + trans_scale * end_lp))
    out = [last]
    for pos in range(L - 1, 0, -1):
        out.append(int(bp[pos, out[-1]]))
    out.reverse()
    return [tags[i] for i in out]


def load_seq_dataset(ds_name):
    ds_dir = BENCHMARK_ROOT / "sequence_labeling" / ds_name
    meta = load_json(ds_dir / "metadata.json")
    train_rows = load_jsonl(ds_dir / "train.jsonl")
    test_rows = load_jsonl(ds_dir / "test.jsonl")
    if ds_name == "ud_ewt_pos":
        tr_x = [r["tokens"] for r in train_rows if r["tokens"]]
        tr_y = [r["upos"] for r in train_rows if r["tokens"]]
        ev_x = [r["tokens"] for r in test_rows if r["tokens"]]
        ev_y = [r["upos"] for r in test_rows if r["tokens"]]
        is_bio = False
    else:
        names = meta["label_schemas"]["ner_tags"]["names"]
        tr_x = [r["tokens"] for r in train_rows if r["tokens"]]
        tr_y = [[names[i] for i in r["ner_tags"]] for r in train_rows if r["tokens"]]
        ev_x = [r["tokens"] for r in test_rows if r["tokens"]]
        ev_y = [[names[i] for i in r["ner_tags"]] for r in test_rows if r["tokens"]]
        is_bio = True
    return tr_x, tr_y, ev_x, ev_y, is_bio


def main():
    for ds_name in ["conll2003", "ud_ewt_pos", "wnut17"]:
        t0 = time.time()
        tr_x, tr_y, ev_x, ev_y, is_bio = load_seq_dataset(ds_name)
        tags = sorted({t for seq in tr_y for t in seq})
        t2i = {t: i for i, t in enumerate(tags)}
        T = len(tags)

        hasher = FeatureHasher(n_features=2 ** 18, input_type="string", alternate_sign=False, dtype=np.float32)

        tr_feats, tr_lens, tr_y_flat = [], [], []
        for toks, yseq in zip(tr_x, tr_y):
            tr_feats.extend(extract_sent_feats(toks))
            tr_lens.append(len(toks))
            tr_y_flat.extend(t2i[t] for t in yseq)
        X_tr = hasher.transform(tr_feats)
        y_idx = np.array(tr_y_flat, dtype=np.int32)
        Y_tr = np.zeros((len(y_idx), T), dtype=np.float32)
        Y_tr[np.arange(len(y_idx)), y_idx] = 1.0

        n_dev_sents = max(300, len(tr_x) // 10)
        n_fit_sents = len(tr_x) - n_dev_sents
        fit_tok_end = sum(tr_lens[:n_fit_sents])

        start_d, end_d, trans_d, valid_d, vstart_d = build_transitions(tr_y[:n_fit_sents], tags, is_bio=is_bio)
        dev_y = tr_y[n_fit_sents:]
        dev_lens = tr_lens[n_fit_sents:]

        best_cfg = (1.0, 0.05)
        best_sc = -1.0
        for alpha in [1.0, 3.0]:
            reg = Ridge(alpha=alpha, solver="lsqr", tol=5e-3, max_iter=150)
            reg.fit(X_tr[:fit_tok_end], Y_tr[:fit_tok_end])
            em_dev = reg.predict(X_tr[fit_tok_end:])
            for ts in [0.02, 0.05, 0.12]:
                ps = []
                off = 0
                for L in dev_lens:
                    ps.append(viterbi_decode(em_dev[off:off + L], start_d, end_d, trans_d, valid_d, vstart_d, tags, trans_scale=ts))
                    off += L
                if is_bio:
                    sc = seqeval_f1(dev_y, ps)
                else:
                    corr = sum(p == g for a, b in zip(ps, dev_y) for p, g in zip(a, b))
                    tot = sum(len(b) for b in dev_y)
                    sc = corr / max(tot, 1)
                if sc > best_sc:
                    best_sc = sc
                    best_cfg = (alpha, ts)

        best_alpha, best_ts = best_cfg
        ev_feats, ev_lens = [], []
        for toks in ev_x:
            ev_feats.extend(extract_sent_feats(toks))
            ev_lens.append(len(toks))
        X_ev = hasher.transform(ev_feats)

        start_f, end_f, trans_f, valid_f, vstart_f = build_transitions(tr_y, tags, is_bio=is_bio)
        reg = Ridge(alpha=best_alpha, solver="lsqr", tol=5e-3, max_iter=150)
        reg.fit(X_tr, Y_tr)
        em_ev = reg.predict(X_ev)

        preds = []
        off = 0
        for L in ev_lens:
            preds.append(viterbi_decode(em_ev[off:off + L], start_f, end_f, trans_f, valid_f, vstart_f, tags, trans_scale=best_ts))
            off += L

        correct = sum(p == g for ps, gs in zip(preds, ev_y) for p, g in zip(ps, gs))
        total = sum(len(gs) for gs in ev_y)
        tok_acc = 100.0 * correct / max(total, 1)
        if is_bio:
            ent_f1 = 100.0 * seqeval_f1(ev_y, preds)
            metrics = {"entity_f1": ent_f1, "token_accuracy": tok_acc, "internal_dev_score": best_sc * 100.0}
        else:
            metrics = {"token_accuracy": tok_acc, "internal_dev_score": best_sc * 100.0}

        save_result(
            iteration=3,
            category="sequence_labeling",
            dataset=ds_name,
            method=f"Discriminative Hashed-Feature Ridge(lsqr, a={best_alpha}) + BIO Viterbi(ts={best_ts})",
            eval_split="test",
            num_train=len(tr_x),
            num_eval=len(ev_x),
            metrics=metrics,
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
