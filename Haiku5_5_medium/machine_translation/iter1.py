"""Iteration 1 - machine translation: IBM Model 1 (EM, counting-based) + word-by-word argmax decoding."""
import collections
import json
import math
import os
import pickle
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import sacrebleu

from common import CACHE, LIMIT, ds_dir, read_jsonl, run_datasets

CAT = "machine_translation"
SPECS = [("multi30k_en_de", "test"), ("iwslt2017_en_de", "test"), ("opus_books_en_fr", "test")]
LANG = {"multi30k_en_de": ("en", "de"), "iwslt2017_en_de": ("en", "de"), "opus_books_en_fr": ("en", "fr")}
TOKRE = re.compile(r"\w+|[^\w\s]")
MAXLEN = 60
EM_ITERS = 4
NULL = "<NULL>"


def tok(s):
    return TOKRE.findall(s)


def load_pairs(ds, split):
    """Raw (source, target) strings. For opus_books, `split` is a key of split_indices.json."""
    src, tgt = LANG[ds]
    d = ds_dir(CAT, ds)
    if ds == "opus_books_en_fr":
        rows = read_jsonl(os.path.join(d, "train.jsonl"))
        idx = json.load(open(os.path.join(d, "split_indices.json"), encoding="utf-8"))[split]
        rows = [rows[i] for i in idx]
        pairs = [(r["translation"][src], r["translation"][tgt]) for r in rows]
    elif ds == "multi30k_en_de":
        rows = read_jsonl(os.path.join(d, f"{split}.jsonl"))
        pairs = [(r[src], r[tgt]) for r in rows]
    else:
        rows = read_jsonl(os.path.join(d, f"{split}.jsonl"))
        pairs = [(r["translation"][src], r["translation"][tgt]) for r in rows]
    return pairs[:LIMIT] if LIMIT else pairs


def tokpairs(raw):
    return [(tok(a), tok(b)) for a, b in raw]


def ibm1_train(tpairs, iters):
    """IBM Model 1 EM. Returns dict (f, e) -> t(e|f)."""
    pairs = [(f, e) for f, e in tpairs if 0 < len(f) <= MAXLEN and 0 < len(e) <= MAXLEN]
    V_e = len({e for _, es in pairs for e in es})
    u = 1.0 / max(1, V_e)
    t = {}
    for _ in range(iters):
        cnt = collections.defaultdict(float)
        tot = collections.defaultdict(float)
        for fs, es in pairs:
            src = [NULL] + fs
            for e in es:
                probs = [t.get((f, e), u) for f in src]
                z = sum(probs)
                for f, p in zip(src, probs):
                    c = p / z
                    cnt[(f, e)] += c
                    tot[f] += c
        t = {k: v / tot[k[0]] for k, v in cnt.items()}
    return t


def get_ibm1(ds, tag, tpairs):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{ds}__{tag}__ibm1.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    t = ibm1_train(tpairs, EM_ITERS)
    with open(path, "wb") as f:
        pickle.dump(t, f, protocol=4)
    return t


def build_options(t, topk):
    best = collections.defaultdict(list)
    for (f, e), p in t.items():
        if f != NULL:
            best[f].append((p, e))
    opts = {}
    for f, lst in best.items():
        lst.sort(reverse=True)
        opts[f] = [(e, math.log(p)) for p, e in lst[:topk]]
    return opts


def evaluate_mt(hyps, refs):
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score / 100
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score / 100
    return {"bleu": bleu, "chrf": chrf}


def translate_argmax(src_toks, opts):
    return " ".join(opts[f][0][0] if f in opts else f for f in src_toks)


def run_dataset(ds, split):
    tr_raw = load_pairs(ds, "train")
    ev_raw = load_pairs(ds, split)
    t = get_ibm1(ds, "full", tokpairs(tr_raw))
    opts = build_options(t, 1)
    hyps = [translate_argmax(tok(s), opts) for s, _ in ev_raw]
    return {
        "method": "IBM Model 1 (4 EM iterations) lexical table + word-by-word argmax translation (monotone, no LM)",
        "num_train": len(tr_raw),
        "num_eval": len(ev_raw),
        "metrics": evaluate_mt(hyps, [r for _, r in ev_raw]),
    }


def main():
    run_datasets(1, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
