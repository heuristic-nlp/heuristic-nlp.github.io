import math
import re
import sys
import time
from collections import Counter, defaultdict
import sacrebleu
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_json, load_jsonl, save_result

TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tok(s):
    return TOK_RE.findall(s)


def detok(tokens):
    if not tokens:
        return ""
    out = tokens[0]
    for t in tokens[1:]:
        if t in {".", ",", "!", "?", ";", ":", ")", "]", "}", "%"}:
            out += t
        elif out.endswith(("(", "[", "{")):
            out += t
        else:
            out += " " + t
    return out


def train_ibm1_argmax(src_sents, tgt_sents, n_iters=6):
    # Initialize uniform sparse counts from co-occurrence
    cooc = defaultdict(set)
    for s, t in zip(src_sents, tgt_sents):
        s_u = set(s)
        t_u = set(t)
        for sw in s_u:
            cooc[sw].update(t_u)
        cooc["<NULL>"].update(t_u)

    t_prob = {}
    for sw, tws in cooc.items():
        u = 1.0 / len(tws)
        t_prob[sw] = {tw: u for tw in tws}

    for _ in range(n_iters):
        counts = defaultdict(lambda: defaultdict(float))
        totals = defaultdict(float)
        for s, t in zip(src_sents, tgt_sents):
            s_ext = ["<NULL>"] + s
            for tw in t:
                denom = 0.0
                for sw in s_ext:
                    denom += t_prob[sw].get(tw, 0.0)
                if denom <= 0.0:
                    continue
                inv_d = 1.0 / denom
                for sw in s_ext:
                    p = t_prob[sw].get(tw, 0.0)
                    if p > 0.0:
                        c = p * inv_d
                        counts[sw][tw] += c
                        totals[sw] += c
        for sw, d in counts.items():
            tot = totals[sw]
            if tot > 0.0:
                t_prob[sw] = {tw: c / tot for tw, c in d.items()}

    best_map = {}
    for sw, d in t_prob.items():
        if sw == "<NULL>" or not d:
            continue
        best_map[sw] = max(d.items(), key=lambda x: x[1])[0]
    return best_map


def load_mt(ds_name):
    ds_dir = BENCHMARK_ROOT / "machine_translation" / ds_name
    if ds_name == "multi30k_en_de":
        tr = load_jsonl(ds_dir / "train.jsonl")
        ev = load_jsonl(ds_dir / "test.jsonl")
        return [(r["en"], r["de"]) for r in tr], [(r["en"], r["de"]) for r in ev], "test"
    elif ds_name == "iwslt2017_en_de":
        tr = load_jsonl(ds_dir / "train.jsonl")
        ev = load_jsonl(ds_dir / "test.jsonl")
        return [(r["translation"]["en"], r["translation"]["de"]) for r in tr], [(r["translation"]["en"], r["translation"]["de"]) for r in ev], "test"
    elif ds_name == "opus_books_en_fr":
        rows = load_jsonl(ds_dir / "train.jsonl")
        idx = load_json(ds_dir / "split_indices.json")
        tr = [(rows[i]["translation"]["en"], rows[i]["translation"]["fr"]) for i in idx["train"]]
        ev = [(rows[i]["translation"]["en"], rows[i]["translation"]["fr"]) for i in idx["test"]]
        return tr, ev, "test"
    raise ValueError(ds_name)


def main():
    for ds_name in ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]:
        t0 = time.time()
        tr, ev, eval_split = load_mt(ds_name)
        src_tr = [tok(s.lower()) for s, _ in tr]
        tgt_tr = [tok(t.lower()) for _, t in tr]
        # Filter very long lines for fast Python IBM-1 EM in iter1
        pairs = [(s, t) for s, t in zip(src_tr, tgt_tr) if 1 <= len(s) <= 45 and 1 <= len(t) <= 45]
        if ds_name != "multi30k_en_de" and len(pairs) > 80000:
            # Uniform deterministic subsample for iter1 Python baseline speed
            step = len(pairs) / 80000.0
            pairs = [pairs[int(i * step)] for i in range(80000)]
        src_fit = [s for s, _ in pairs]
        tgt_fit = [t for _, t in pairs]

        lex = train_ibm1_argmax(src_fit, tgt_fit, n_iters=6)
        hyps = []
        refs = []
        for s, ref in ev:
            st = tok(s)
            out = []
            for w in st:
                wl = w.lower()
                tw = lex.get(wl, wl)
                if w and w[0].isupper() and tw:
                    tw = tw[0].upper() + tw[1:]
                out.append(tw)
            hyps.append(detok(out))
            refs.append(ref)

        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        save_result(
            iteration=1,
            category="machine_translation",
            dataset=ds_name,
            method="IBM Model 1 EM word-to-word argmax translation (Python)",
            eval_split=eval_split,
            num_train=len(tr),
            num_eval=len(ev),
            metrics={"bleu": bleu, "chrf": chrf},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
