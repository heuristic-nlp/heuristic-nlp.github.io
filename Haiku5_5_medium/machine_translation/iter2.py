"""Iteration 2 - machine translation: IBM Model 1 top-3 options + absolute-discount bigram target LM + beam search."""
import math
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from common import run_datasets
from iter1 import (CAT, SPECS, load_pairs, tokpairs, tok, get_ibm1, build_options, evaluate_mt)

LAM = 0.5
BEAM = 5
TOPK = 3


class BigramLM:
    """Interpolated absolute-discounting bigram LM over target tokens (train only)."""

    def __init__(self, sents, d=0.75):
        self.d = d
        self.bc = collections.Counter()
        self.ctx = collections.Counter()
        self.nfol = collections.Counter()
        self.uni = collections.Counter()
        for es in sents:
            seq = ["<s>"] + es + ["</s>"]
            for a, b in zip(seq, seq[1:]):
                if self.bc[(a, b)] == 0:
                    self.nfol[a] += 1
                self.bc[(a, b)] += 1
                self.ctx[a] += 1
                self.uni[b] += 1
        self.N = sum(self.uni.values())
        self.V = len(self.uni) + 1

    def pu(self, b):
        return (self.uni[b] + 0.5) / (self.N + 0.5 * self.V)

    def logp(self, a, b):
        c = self.ctx[a]
        pu = self.pu(b)
        if c == 0:
            return math.log(pu)
        p = max(self.bc[(a, b)] - self.d, 0.0) / c + self.d * self.nfol[a] / c * pu
        return math.log(p)


def beam_translate(src_toks, opts, lm, lam=LAM, beam=BEAM):
    hyps = [(0.0, "<s>", ())]
    for f in src_toks:
        cands = opts.get(f) or [(f, math.log(1e-4))]  # copy OOV words
        new = []
        for sc, prev, out in hyps:
            for e, lp in cands:
                new.append((sc + lp + lam * lm.logp(prev, e), e, out + (e,)))
        new.sort(key=lambda x: -x[0])
        hyps = new[:beam]
    best = max(hyps, key=lambda h: h[0] + lam * lm.logp(h[1], "</s>"))
    return " ".join(best[2])


def run_dataset(ds, split):
    tr_raw = load_pairs(ds, "train")
    tr = tokpairs(tr_raw)
    t = get_ibm1(ds, "full", tr)
    opts = build_options(t, TOPK)
    lm = BigramLM([e for _, e in tr])
    ev_raw = load_pairs(ds, split)
    hyps = [beam_translate(tok(s), opts, lm) for s, _ in ev_raw]
    return {
        "method": (f"IBM Model 1 top-{TOPK} lexical options + absolute-discount bigram target LM "
                   f"(lambda={LAM}), monotone beam search (beam={BEAM})"),
        "num_train": len(tr_raw),
        "num_eval": len(ev_raw),
        "metrics": evaluate_mt(hyps, [r for _, r in ev_raw]),
    }


def main():
    run_datasets(2, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
