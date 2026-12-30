"""Iteration 3 - machine translation: IBM Model 1 and LM weights/beam/top-k tuned on 300 internal train pairs.
Final model is fit on the remaining train pairs; the eval split is decoded once."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from common import run_datasets, split_dev
from iter1 import CAT, SPECS, load_pairs, tokpairs, tok, get_ibm1, build_options, evaluate_mt
from iter2 import BigramLM, beam_translate

DEV_N = 300
LAM_GRID = [0.2, 0.5, 1.0]
BEAM_GRID = [5, 20]
TOPK_GRID = [3, 5]


def run_dataset(ds, split):
    raw = load_pairs(ds, "train")
    tr_raw, dev_raw = split_dev(raw, seed=0, n=min(DEV_N, max(1, len(raw) // 10)))
    tr = tokpairs(tr_raw)
    t = get_ibm1(ds, "minus_dev", tr)
    opts5 = build_options(t, max(TOPK_GRID))
    lm = BigramLM([e for _, e in tr])
    dev_refs = [r for _, r in dev_raw]
    dev_src = [tok(s) for s, _ in dev_raw]

    best = None
    for k in TOPK_GRID:
        opts = {f: v[:k] for f, v in opts5.items()}
        for lam in LAM_GRID:
            for beam in BEAM_GRID:
                hyps = [beam_translate(s, opts, lm, lam, beam) for s in dev_src]
                score = evaluate_mt(hyps, dev_refs)["bleu"]
                if best is None or score > best[0]:
                    best = (score, k, lam, beam)
    _, k, lam, beam = best

    ev_raw = load_pairs(ds, split)
    opts = {f: v[:k] for f, v in opts5.items()}
    hyps = [beam_translate(tok(s), opts, lm, lam, beam) for s, _ in ev_raw]
    return {
        "method": (f"IBM Model 1 top-{k} options + absolute-discount bigram LM (lambda={lam}), monotone beam "
                   f"search (beam={beam}); settings selected on {len(dev_raw)} internal train pairs "
                   f"(dev BLEU={best[0]:.4f})"),
        "num_train": len(tr_raw),
        "num_eval": len(ev_raw),
        "metrics": evaluate_mt(hyps, [r for _, r in ev_raw]),
    }


def main():
    run_datasets(3, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
