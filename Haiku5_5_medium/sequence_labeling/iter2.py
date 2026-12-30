"""Iteration 2 - sequence labeling: trigram HMM with interpolated transitions + second-order Viterbi."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

from common import run_datasets
from iter1 import (CAT, SPECS, PRIMARY, get_data, build_emission, encode, evaluate)

DEFAULT_LAMBDAS = (0.1, 0.3, 0.6)  # unigram, bigram, trigram interpolation weights


def trigram_logtrans(seqs, K, lams):
    C3 = np.zeros((K + 1, K + 1, K))
    C2 = np.zeros((K + 1, K))
    C1 = np.zeros(K)
    for tags in seqs:
        seq = [K, K] + list(tags)
        for i in range(2, len(seq)):
            a, b, c = seq[i - 2], seq[i - 1], seq[i]
            C3[a, b, c] += 1
            C2[b, c] += 1
            C1[c] += 1
    ctx3 = C3.sum(2)
    P3 = np.divide(C3, ctx3[:, :, None], out=np.zeros_like(C3), where=ctx3[:, :, None] > 0)
    rows2 = C2.sum(1)
    P2 = np.divide(C2, rows2[:, None], out=np.zeros_like(C2), where=rows2[:, None] > 0)
    P1 = C1 / max(1.0, C1.sum())
    l1, l2, l3 = lams
    P = l3 * P3 + l2 * P2[None, :, :] + l1 * P1[None, None, :]
    return np.log(P + 1e-12)  # Tr[a, b, c] = log P(c | a, b); index K is START


def viterbi3(E, Tr):
    """States are (prev_tag, tag); prev_tag may be START (= K) only at position 0."""
    n, K = E.shape
    NEG = -1e18
    delta = np.full((K + 1, K), NEG)
    delta[K, :] = Tr[K, K, :] + E[0]
    bps = [None] * n
    for i in range(1, n):
        cand = delta[:, :, None] + Tr[:, :K, :]      # (a, p, c)
        bp = cand.argmax(0)                           # (p, c) -> a
        new = np.full((K + 1, K), NEG)
        new[:K, :] = cand.max(0) + E[i][None, :]
        delta = new
        bps[i] = bp
    x, y = divmod(int(delta.argmax()), K)
    path = [y]
    cur = (x, y)
    for i in range(n - 1, 0, -1):
        x, y = cur
        path.append(x)
        cur = (int(bps[i][x, y]), x)
    return path[::-1]


def decode_split(ds, tr, ev, lams, min_count):
    tagset = sorted({t for _, tags in tr for t in tags})
    t2i = {t: i for i, t in enumerate(tagset)}
    K = len(tagset)
    syms, logE = build_emission(tr, t2i, K, min_count)
    V = logE.shape[0] - 1
    Tr = trigram_logtrans([[t2i[t] for t in tags] for _, tags in tr], K, lams)
    pred = [[tagset[i] for i in viterbi3(logE[encode(toks, syms, V)], Tr)] for toks, _ in ev]
    return pred


def run_dataset(ds, split, lams=DEFAULT_LAMBDAS, min_count=2):
    tr, ev = get_data(ds, split)
    pred = decode_split(ds, tr, ev, lams, min_count)
    gold = [tags for _, tags in ev]
    return {
        "method": ("Trigram HMM with interpolated (0.1/0.3/0.6) transitions, shape-suffix emission backoff, "
                   "second-order Viterbi"),
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": evaluate(ds, gold, pred),
    }


def main():
    run_datasets(2, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
