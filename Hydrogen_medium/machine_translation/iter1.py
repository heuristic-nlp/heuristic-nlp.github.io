import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
import sacrebleu

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter1'

DATASETS = {
    'multi30k_en_de': ('en', 'de', 'direct'),
    'iwslt2017_en_de': ('en', 'de', 'nested'),
    'opus_books_en_fr': ('en', 'fr', 'indexed'),
}

TOKEN_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]")

def tokenize(s):
    return TOKEN_RE.findall(s)

def detokenize(tokens):
    if not tokens:
        return ''
    out = []
    no_space_before = {'.', ',', '!', '?', ';', ':', ')', ']', '}', '%', "n't", "'s", "'re", "'ve", "'m", "'d", "'ll"}
    no_space_after = {'(', '[', '{', '$'}
    for i, tok in enumerate(tokens):
        if i == 0:
            out.append(tok)
        elif tok in no_space_before or (len(tok) == 1 and tok in '.,!?;:)'):
            out.append(tok)
        elif out[-1] in no_space_after:
            out.append(tok)
        else:
            out.append(' ' + tok)
    return ''.join(out)

def load_mt(dataset):
    src_lang, tgt_lang, mode = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'machine_translation', dataset)
    if mode == 'direct':
        tr_src, tr_tgt = [], []
        with open(os.path.join(d_dir, 'train.jsonl'), 'r', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                tr_src.append(r[src_lang])
                tr_tgt.append(r[tgt_lang])
        ev_src, ev_tgt = [], []
        with open(os.path.join(d_dir, 'test.jsonl'), 'r', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                ev_src.append(r[src_lang])
                ev_tgt.append(r[tgt_lang])
        return tr_src, tr_tgt, ev_src, ev_tgt, 'test'
    elif mode == 'nested':
        tr_src, tr_tgt = [], []
        with open(os.path.join(d_dir, 'train.jsonl'), 'r', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)['translation']
                tr_src.append(r[src_lang])
                tr_tgt.append(r[tgt_lang])
        ev_src, ev_tgt = [], []
        with open(os.path.join(d_dir, 'test.jsonl'), 'r', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)['translation']
                ev_src.append(r[src_lang])
                ev_tgt.append(r[tgt_lang])
        return tr_src, tr_tgt, ev_src, ev_tgt, 'test'
    else:
        si = json.load(open(os.path.join(d_dir, 'split_indices.json'), 'r', encoding='utf-8'))
        tr_idx = set(si['train'])
        ev_idx = set(si['test'])
        all_rows = {}
        with open(os.path.join(d_dir, 'train.jsonl'), 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i in tr_idx or i in ev_idx:
                    r = json.loads(line)['translation']
                    all_rows[i] = (r[src_lang], r[tgt_lang])
        tr_src = [all_rows[i][0] for i in si['train']]
        tr_tgt = [all_rows[i][1] for i in si['train']]
        ev_src = [all_rows[i][0] for i in si['test']]
        ev_tgt = [all_rows[i][1] for i in si['test']]
        return tr_src, tr_tgt, ev_src, ev_tgt, 'test'

def train_ibm1_and_lm(tr_src, tr_tgt, n_iters=4, top_k=6):
    # Tokenize lowercased for IBM1, also track cased surface forms for target
    src_sents = []
    tgt_sents = []
    case_counts = defaultdict(Counter)
    unigram = Counter()
    bigram = defaultdict(Counter)
    trigram = defaultdict(Counter)

    for s_str, t_str in zip(tr_src, tr_tgt):
        st = [w.lower() for w in tokenize(s_str)]
        tt_raw = tokenize(t_str)
        tt = [w.lower() for w in tt_raw]
        if not st or not tt:
            continue
        src_sents.append(['<NULL>'] + st)
        tgt_sents.append(tt)
        for w_raw, w_low in zip(tt_raw, tt):
            case_counts[w_low][w_raw] += 1
        padded = ['<s>', '<s>'] + tt + ['</s>']
        for i in range(2, len(padded)):
            w0, w1, w2 = padded[i - 2], padded[i - 1], padded[i]
            unigram[w2] += 1
            bigram[w1][w2] += 1
            trigram[(w0, w1)][w2] += 1

    # Integerize vocabulary for fast IBM1 EM
    src_vocab = {'<NULL>': 0}
    tgt_vocab = {}
    s_ids_list, t_ids_list = [], []
    cooc = defaultdict(set)
    for st, tt in zip(src_sents, tgt_sents):
        s_ids = [src_vocab.setdefault(w, len(src_vocab)) for w in st]
        t_ids = [tgt_vocab.setdefault(w, len(tgt_vocab)) for w in tt]
        s_ids_list.append(s_ids)
        t_ids_list.append(t_ids)
        for sw in set(s_ids):
            for tw in set(t_ids):
                cooc[sw].add(tw)

    inv_tgt = {i: w for w, i in tgt_vocab.items()}
    # Initialize uniform P(t | s) over observed co-occurrences
    probs = {}
    for sw, tws in cooc.items():
        p = 1.0 / len(tws)
        probs[sw] = {tw: p for tw in tws}

    for it in range(n_iters):
        counts = defaultdict(lambda: defaultdict(float))
        totals = defaultdict(float)
        for s_ids, t_ids in zip(s_ids_list, t_ids_list):
            for tw in t_ids:
                z = 0.0
                for sw in s_ids:
                    z += probs[sw].get(tw, 1e-9)
                if z <= 0.0:
                    continue
                inv_z = 1.0 / z
                for sw in s_ids:
                    c = probs[sw].get(tw, 1e-9) * inv_z
                    counts[sw][tw] += c
                    totals[sw] += c
        for sw, tw_map in counts.items():
            tot = totals[sw]
            if tot > 0:
                probs[sw] = {tw: c / tot for tw, c in tw_map.items()}

    # Extract top-K translations per source word
    lex_table = {}
    for w, sw in src_vocab.items():
        if w == '<NULL>' or sw not in probs:
            continue
        items = sorted(probs[sw].items(), key=lambda x: x[1], reverse=True)[:top_k]
        lex_table[w] = [(inv_tgt[tw], math.log(max(p, 1e-9))) for tw, p in items]

    # Build Stupid Backoff LM log probs
    total_uni = sum(unigram.values()) + 1e-9
    lm_uni = {w: math.log(c / total_uni) for w, c in unigram.items()}
    lm_bi = {}
    for w1, cnts in bigram.items():
        tot = sum(cnts.values())
        lm_bi[w1] = {w2: math.log(c / tot) for w2, c in cnts.items()}
    lm_tri = {}
    for ctx, cnts in trigram.items():
        tot = sum(cnts.values())
        lm_tri[ctx] = {w2: math.log(c / tot) for w2, c in cnts.items()}

    best_case = {w: cnts.most_common(1)[0][0] for w, cnts in case_counts.items()}
    return lex_table, lm_uni, lm_bi, lm_tri, best_case

_G_MODEL = None
def _init_mt(model):
    global _G_MODEL
    _G_MODEL = model

def _lm_score(w0, w1, w2, lm_uni, lm_bi, lm_tri):
    tri = lm_tri.get((w0, w1))
    if tri and w2 in tri:
        return tri[w2]
    bi = lm_bi.get(w1)
    if bi and w2 in bi:
        return bi[w2] + math.log(0.4)
    return lm_uni.get(w2, -15.0) + math.log(0.16)

def translate_sent(src_str):
    lex_table, lm_uni, lm_bi, lm_tri, best_case = _G_MODEL
    toks_raw = tokenize(src_str)
    if not toks_raw:
        return ''
    beam_size = 4
    lm_w = 0.5
    # Beam state: (score, prev2, prev1, out_tokens)
    beams = [(0.0, '<s>', '<s>', [])]
    for idx, w_raw in enumerate(toks_raw):
        wl = w_raw.lower()
        cands = lex_table.get(wl)
        if not cands:
            cands = [(w_raw, 0.0)]
        next_beams = []
        for sc, p2, p1, out in beams:
            for tgt_w, lp in cands:
                lm_sc = _lm_score(p2, p1, tgt_w, lm_uni, lm_bi, lm_tri)
                if tgt_w in best_case:
                    surf = best_case[tgt_w]
                    if idx == 0 and surf and surf[0].islower():
                        surf = surf[0].upper() + surf[1:]
                else:
                    surf = w_raw if tgt_w == w_raw else tgt_w
                next_beams.append((sc + lp + lm_w * lm_sc, p1, tgt_w, out + [surf]))
        next_beams.sort(key=lambda x: x[0], reverse=True)
        beams = next_beams[:beam_size]
    best_out = beams[0][3]
    return detokenize(best_out)

def run_dataset(dataset):
    t0 = time.time()
    tr_src, tr_tgt, ev_src, ev_tgt, eval_split = load_mt(dataset)
    model = train_ibm1_and_lm(tr_src, tr_tgt, n_iters=4, top_k=6)
    with Pool(16, initializer=_init_mt, initargs=(model,)) as pool:
        hyps = pool.map(translate_sent, ev_src, chunksize=100)

    bleu = float(sacrebleu.corpus_bleu(hyps, [ev_tgt]).score)
    chrf = float(sacrebleu.corpus_chrf(hyps, [ev_tgt]).score)
    elapsed = time.time() - t0

    res = {
        'iteration': 1,
        'category': 'machine_translation',
        'dataset': dataset,
        'method': 'IBM Model 1 (4 EM iters) + 3-gram Stupid Backoff LM + beam search',
        'eval_split': eval_split,
        'num_train': len(tr_src),
        'num_eval': len(ev_src),
        'metrics': {'bleu': round(bleu, 5), 'chrf': round(chrf, 5)},
        'elapsed_sec': round(elapsed, 2),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f'machine_translation__{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f'[iter1][machine_translation/{dataset}] bleu={bleu:.3f}, chrf={chrf:.3f} ({elapsed:.2f}s)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
