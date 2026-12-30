"""Iteration 1 - sequence labeling: bigram HMM (counting-based emissions/transitions) + Viterbi."""
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from seqeval.metrics import f1_score as seq_f1

from common import load_meta, load_split, run_datasets

CAT = "sequence_labeling"
SPECS = [("conll2003", "test"), ("ud_ewt_pos", "test"), ("wnut17", "test")]
NER = {"conll2003", "wnut17"}
PRIMARY = {"conll2003": "entity_f1", "wnut17": "entity_f1", "ud_ewt_pos": "token_accuracy"}


def get_data(ds, split):
    names = load_meta(CAT, ds).get("label_schemas", {}).get("ner_tags", {}).get("names")

    def conv(rows):
        out = []
        for r in rows:
            if ds == "ud_ewt_pos":
                tags = list(r["upos"])
            else:
                tags = [names[t] if isinstance(t, int) else t for t in r["ner_tags"]]
            if r["tokens"] and len(tags) == len(r["tokens"]):
                out.append((r["tokens"], tags))
        return out

    return conv(load_split(CAT, ds, "train")), conv(load_split(CAT, ds, split))


def unk_sym(w):
    """Shape + suffix class used for rare / unseen words."""
    if any(c.isdigit() for c in w):
        s = "D"
    elif w.isupper() and len(w) > 1:
        s = "AA"
    elif w[:1].isupper():
        s = "Aa"
    else:
        s = "a"
    if not any(c.isalnum() for c in w):
        s = "P"
    return f"<U:{s}:{w[-2:].lower()}>"


def build_emission(tr, t2i, K, min_count):
    wc = Counter(w for toks, _ in tr for w in toks)
    syms, R, C = {}, [], []
    for toks, tags in tr:
        for w, t in zip(toks, tags):
            s = w if wc[w] >= min_count else unk_sym(w)
            R.append(syms.setdefault(s, len(syms)))
            C.append(t2i[t])
    V = len(syms)
    cnt = np.zeros((V, K))
    np.add.at(cnt, (np.array(R), np.array(C)), 1)
    tot = cnt.sum(0)
    logE = np.log((cnt + 0.01) / (tot + 0.01 * V))
    oov = np.log(0.01 / (tot + 0.01 * V))
    return syms, np.vstack([logE, oov[None, :]])


def lookup_idx(w, syms, V):
    i = syms.get(w)
    if i is None:
        i = syms.get(unk_sym(w), V)
    return i


def encode(toks, syms, V):
    return np.array([lookup_idx(w, syms, V) for w in toks], dtype=int)


def bigram_trans(seqs, K, alpha=0.1):
    C = np.zeros((K + 1, K))
    for tags in seqs:
        prev = K
        for t in tags:
            C[prev, t] += 1
            prev = t
    return np.log((C + alpha) / (C.sum(1, keepdims=True) + alpha * K))


def viterbi2(E, A):
    n, K = E.shape
    delta = A[K] + E[0]
    bp = np.zeros((n, K), dtype=int)
    for i in range(1, n):
        M = delta[:, None] + A[:K]
        bp[i] = M.argmax(0)
        delta = M.max(0) + E[i]
    path = [int(delta.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i][path[-1]]))
    return path[::-1]


def evaluate(ds, gold, pred):
    total = sum(len(g) for g in gold)
    correct = sum(a == b for gs, ps in zip(gold, pred) for a, b in zip(gs, ps))
    out = {"token_accuracy": correct / max(1, total)}
    if ds in NER:
        out["entity_f1"] = seq_f1(gold, pred)
    return out


def run_dataset(ds, split, min_count=2):
    tr, ev = get_data(ds, split)
    tagset = sorted({t for _, tags in tr for t in tags})
    t2i = {t: i for i, t in enumerate(tagset)}
    K = len(tagset)
    syms, logE = build_emission(tr, t2i, K, min_count)
    V = logE.shape[0] - 1
    A = bigram_trans([[t2i[t] for t in tags] for _, tags in tr], K)
    pred = [[tagset[i] for i in viterbi2(logE[encode(toks, syms, V)], A)] for toks, _ in ev]
    gold = [tags for _, tags in ev]
    m = evaluate(ds, gold, pred)
    return {
        "method": "Bigram HMM: word/shape-suffix emission counts + tag bigram transitions, Viterbi decoding",
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": m,
    }


def main():
    run_datasets(1, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
