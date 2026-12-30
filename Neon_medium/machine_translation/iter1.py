#!/usr/bin/env python3
"""Iter 1 (Machine Translation): IBM Model 1 EM Word Alignment + Greedy Lexical Translation (No NN, No GD)."""
import collections, re, sys, time

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_mt, save_hl_result

TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def tokenize(s):
    return TOK_RE.findall(s)

def detokenize(toks):
    out = []
    for t in toks:
        if out and t in ".,!?;:%)]}'":
            out[-1] = out[-1] + t
        elif out and out[-1] in "([{'":
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out)

def get_pair(r, name):
    if name == "multi30k_en_de":
        return r["en"], r["de"]
    elif name == "iwslt2017_en_de":
        return r["translation"]["en"], r["translation"]["de"]
    else:
        return r["translation"]["en"], r["translation"]["fr"]

def train_ibm1(pairs, n_iter=5):
    cooc = collections.defaultdict(set)
    for src, tgt in pairs:
        for s in src:
            cooc[s].update(tgt)
    t_prob = {s: {t: 1.0 / len(ts) for t in ts} for s, ts in cooc.items() if ts}
    for _ in range(n_iter):
        counts = collections.defaultdict(lambda: collections.defaultdict(float))
        totals = collections.defaultdict(float)
        for src, tgt in pairs:
            for t in tgt:
                z = 1e-12
                for s in src:
                    z += t_prob.get(s, {}).get(t, 0.0)
                for s in src:
                    p = t_prob.get(s, {}).get(t, 0.0)
                    if p > 0:
                        c = p / z
                        counts[s][t] += c
                        totals[s] += c
        for s, tdict in counts.items():
            tot = totals[s]
            if tot > 0:
                t_prob[s] = {t: v / tot for t, v in tdict.items()}
    best_trans = {}
    for s, tdict in t_prob.items():
        best_trans[s] = max(tdict.items(), key=lambda x: x[1])[0]
    return best_trans

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("machine_translation", name)
    tr_pairs = []
    for r in train_rows:
        s, t = get_pair(r, name)
        st, tt = [w.lower() for w in tokenize(s)], [w.lower() for w in tokenize(t)]
        if st and tt and len(st) <= 80 and len(tt) <= 80:
            tr_pairs.append((st, tt))

    lex = train_ibm1(tr_pairs, n_iter=5)

    hyps, refs = [], []
    for r in eval_rows:
        s, t = get_pair(r, name)
        refs.append(t)
        s_toks = tokenize(s)
        out_toks = []
        for idx, tok in enumerate(s_toks):
            tr = lex.get(tok.lower(), tok)
            if idx == 0 and tok[0].isupper() and tr:
                tr = tr[0].upper() + tr[1:]
            out_toks.append(tr)
        hyps.append(detokenize(out_toks))

    metrics = evaluate_mt(hyps, refs)
    save_hl_result(1, "machine_translation", name, "IBM Model 1 EM + Greedy Word Translation", eval_split, len(train_rows), len(eval_rows), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]:
        run_dataset(ds)
