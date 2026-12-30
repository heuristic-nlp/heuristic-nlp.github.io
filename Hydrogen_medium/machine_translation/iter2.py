import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
import sacrebleu

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter2'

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

def run_ibm1_fast(s_sents, t_sents, n_iters=3):
    # s_sents, t_sents are lists of int IDs; s_sents has 0 (<NULL>) prepended
    cooc = defaultdict(set)
    for s_ids, t_ids in zip(s_sents, t_sents):
        s_set = set(s_ids)
        t_set = set(t_ids)
        for sw in s_set:
            cooc[sw].update(t_set)

    probs = {}
    for sw, tws in cooc.items():
        p = 1.0 / len(tws)
        probs[sw] = {tw: p for tw in tws}

    for it in range(n_iters):
        counts = defaultdict(lambda: defaultdict(float))
        totals = defaultdict(float)
        for s_ids, t_ids in zip(s_sents, t_sents):
            for tw in t_ids:
                z = 0.0
                for sw in s_ids:
                    z += probs[sw].get(tw, 0.0)
                if z <= 1e-12:
                    continue
                inv_z = 1.0 / z
                for sw in s_ids:
                    p_st = probs[sw].get(tw, 0.0)
                    if p_st > 0.0:
                        c = p_st * inv_z
                        counts[sw][tw] += c
                        totals[sw] += c
        for sw, tw_map in counts.items():
            tot = totals[sw]
            if tot > 0.0:
                if it == 0 and len(tw_map) > 40:
                    # Prune tail after iter 0 for speed
                    top_items = sorted(tw_map.items(), key=lambda x: x[1], reverse=True)[:40]
                    sub_tot = sum(c for _, c in top_items)
                    probs[sw] = {tw: c / sub_tot for tw, c in top_items}
                else:
                    probs[sw] = {tw: c / tot for tw, c in tw_map.items()}
    return probs

def grow_diag_symmetrize(a_f2e, a_e2f, len_s, len_t):
    # a_f2e: set of (i, j) where i in 0..len_s-1, j in 0..len_t-1
    aligned = a_f2e & a_e2f
    union = a_f2e | a_e2f
    aligned_s = {i for i, _ in aligned}
    aligned_t = {j for _, j in aligned}
    neighbors = [(-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    added = True
    while added:
        added = False
        for i in range(len_s):
            for j in range(len_t):
                if (i, j) in aligned:
                    continue
                if (i not in aligned_s or j not in aligned_t) and (i, j) in union:
                    if any((i + di, j + dj) in aligned for di, dj in neighbors):
                        aligned.add((i, j))
                        aligned_s.add(i)
                        aligned_t.add(j)
                        added = True
    for i in range(len_s):
        for j in range(len_t):
            if (i not in aligned_s or j not in aligned_t) and (i, j) in union:
                aligned.add((i, j))
                aligned_s.add(i)
                aligned_t.add(j)
    return aligned

def extract_phrases_from_pair(st, tt, aligned, max_len=4):
    len_s, len_t = len(st), len(tt)
    s_to_t = defaultdict(list)
    t_to_s = defaultdict(list)
    for i, j in aligned:
        s_to_t[i].append(j)
        t_to_s[j].append(i)

    phrases = []
    for s1 in range(len_s):
        for s2 in range(s1, min(len_s, s1 + max_len)):
            t_pts = []
            for i in range(s1, s2 + 1):
                t_pts.extend(s_to_t[i])
            if not t_pts:
                continue
            t_min, t_max = min(t_pts), max(t_pts)
            if t_max - t_min + 1 > max_len:
                continue
            # Check consistency
            ok = True
            for j in range(t_min, t_max + 1):
                for i in t_to_s[j]:
                    if i < s1 or i > s2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue
            phrases.append((tuple(st[s1:s2 + 1]), tuple(tt[t_min:t_max + 1])))
            # Also extend unaligned boundary target words (up to 1 on each side)
            if t_min > 0 and not t_to_s[t_min - 1] and (t_max - (t_min - 1) + 1) <= max_len:
                phrases.append((tuple(st[s1:s2 + 1]), tuple(tt[t_min - 1:t_max + 1])))
            if t_max + 1 < len_t and not t_to_s[t_max + 1] and (t_max + 1 - t_min + 1) <= max_len:
                phrases.append((tuple(st[s1:s2 + 1]), tuple(tt[t_min:t_max + 2])))
    return phrases

def train_pbsmt(tr_src, tr_tgt, max_phrase_len=4, top_k=6):
    src_sents_tok, tgt_sents_tok = [], []
    case_counts = defaultdict(Counter)
    unigram = Counter()
    bigram = defaultdict(Counter)
    trigram = defaultdict(Counter)
    fourgram = defaultdict(Counter)

    for s_str, t_str in zip(tr_src, tr_tgt):
        st = [w.lower() for w in tokenize(s_str)]
        tt_raw = tokenize(t_str)
        tt = [w.lower() for w in tt_raw]
        if not st or not tt or len(st) > 65 or len(tt) > 65:
            continue
        src_sents_tok.append(st)
        tgt_sents_tok.append(tt)
        for w_raw, w_low in zip(tt_raw, tt):
            case_counts[w_low][w_raw] += 1
        padded = ['<s>', '<s>', '<s>'] + tt + ['</s>']
        for i in range(3, len(padded)):
            w0, w1, w2, w3 = padded[i - 3], padded[i - 2], padded[i - 1], padded[i]
            unigram[w3] += 1
            bigram[w2][w3] += 1
            trigram[(w1, w2)][w3] += 1
            fourgram[(w0, w1, w2)][w3] += 1

    src_vocab = {'<NULL>': 0}
    tgt_vocab = {'<NULL>': 0}
    s_ids_null, t_ids_plain = [], []
    t_ids_null, s_ids_plain = [], []
    for st, tt in zip(src_sents_tok, tgt_sents_tok):
        si = [src_vocab.setdefault(w, len(src_vocab)) for w in st]
        ti = [tgt_vocab.setdefault(w, len(tgt_vocab)) for w in tt]
        s_ids_null.append([0] + si)
        t_ids_plain.append(ti)
        t_ids_null.append([0] + ti)
        s_ids_plain.append(si)

    probs_s2t = run_ibm1_fast(s_ids_null, t_ids_plain, n_iters=3)
    probs_t2s = run_ibm1_fast(t_ids_null, s_ids_plain, n_iters=3)

    phrase_counts = defaultdict(Counter)
    for st, tt, si_n, ti_p, ti_n, si_p in zip(src_sents_tok, tgt_sents_tok, s_ids_null, t_ids_plain, t_ids_null, s_ids_plain):
        # Viterbi alignment for IBM1 in both directions
        a_s2t = set()
        for j, tw in enumerate(ti_p):
            best_i, best_p = -1, -1.0
            for idx_i, sw in enumerate(si_n):
                p = probs_s2t[sw].get(tw, 0.0)
                if p > best_p:
                    best_p = p
                    best_i = idx_i
            if best_i > 0:  # skip <NULL> at 0
                a_s2t.add((best_i - 1, j))

        a_t2s = set()
        for i, sw in enumerate(si_p):
            best_j, best_p = -1, -1.0
            for idx_j, tw in enumerate(ti_n):
                p = probs_t2s[tw].get(sw, 0.0)
                if p > best_p:
                    best_p = p
                    best_j = idx_j
            if best_j > 0:
                a_t2s.add((i, best_j - 1))

        aligned = grow_diag_symmetrize(a_s2t, a_t2s, len(st), len(tt))
        for sp, tp in extract_phrases_from_pair(st, tt, aligned, max_len=max_phrase_len):
            phrase_counts[sp][tp] += 1

    inv_tgt = {i: w for w, i in tgt_vocab.items()}
    lex_table = {}
    for w, sw in src_vocab.items():
        if w == '<NULL>' or sw not in probs_s2t:
            continue
        items = sorted(probs_s2t[sw].items(), key=lambda x: x[1], reverse=True)[:top_k]
        lex_table[w] = [(inv_tgt[tw], math.log(max(p, 1e-9))) for tw, p in items]

    phrase_table = {}
    for sp, t_cnts in phrase_counts.items():
        tot = sum(t_cnts.values())
        if tot < 2 and len(sp) > 1:
            continue
        items = t_cnts.most_common(top_k)
        phrase_table[sp] = [(tp, math.log(c / tot)) for tp, c in items]

    total_uni = sum(unigram.values()) + 1e-9
    lm_uni = {w: math.log(c / total_uni) for w, c in unigram.items()}
    lm_bi = {w1: {w2: math.log(c / sum(cnts.values())) for w2, c in cnts.items()} for w1, cnts in bigram.items()}
    lm_tri = {ctx: {w2: math.log(c / sum(cnts.values())) for w2, c in cnts.items()} for ctx, cnts in trigram.items()}
    lm_4 = {ctx: {w3: math.log(c / sum(cnts.values())) for w3, c in cnts.items()} for ctx, cnts in fourgram.items()}

    best_case = {w: cnts.most_common(1)[0][0] for w, cnts in case_counts.items()}
    return phrase_table, lex_table, lm_uni, lm_bi, lm_tri, lm_4, best_case

_G_MODEL = None
def _init_mt(model):
    global _G_MODEL
    _G_MODEL = model

def _lm_score(w0, w1, w2, w3, lm_uni, lm_bi, lm_tri, lm_4):
    g4 = lm_4.get((w0, w1, w2))
    if g4 and w3 in g4:
        return g4[w3]
    g3 = lm_tri.get((w1, w2))
    if g3 and w3 in g3:
        return g3[w3] + math.log(0.4)
    g2 = lm_bi.get(w2)
    if g2 and w3 in g2:
        return g2[w3] + math.log(0.16)
    return lm_uni.get(w3, -15.0) + math.log(0.064)

def translate_sent(src_str):
    phrase_table, lex_table, lm_uni, lm_bi, lm_tri, lm_4, best_case = _G_MODEL
    toks_raw = tokenize(src_str)
    if not toks_raw:
        return ''
    n = len(toks_raw)
    toks_low = [w.lower() for w in toks_raw]
    beam_size = 5
    lm_w = 0.45
    phrase_bonus = 0.35

    # DP beam over source position pos = 0..n
    # states[pos] = list of (score, p3, p2, p1, out_list)
    states = [[] for _ in range(n + 1)]
    states[0] = [(0.0, '<s>', '<s>', '<s>', [])]

    for pos in range(n):
        if not states[pos]:
            continue
        states[pos].sort(key=lambda x: x[0], reverse=True)
        beams = states[pos][:beam_size]

        # Try phrase lengths 1..4
        for L in range(1, min(5, n - pos + 1)):
            sp = tuple(toks_low[pos:pos + L])
            cands = phrase_table.get(sp)
            if not cands and L == 1:
                w = sp[0]
                if w in lex_table:
                    cands = [((tw,), lp) for tw, lp in lex_table[w]]
                else:
                    cands = [((toks_raw[pos],), 0.0)]
            if not cands:
                continue

            bonus = phrase_bonus * (L - 1)
            for sc, p3, p2, p1, out in beams:
                for tp, lp in cands:
                    cur_sc = sc + lp + bonus
                    c3, c2, c1 = p3, p2, p1
                    new_out = list(out)
                    for tw in tp:
                        cur_sc += lm_w * _lm_score(c3, c2, c1, tw, lm_uni, lm_bi, lm_tri, lm_4)
                        c3, c2, c1 = c2, c1, tw
                        if tw in best_case:
                            surf = best_case[tw]
                            if not new_out and surf and surf[0].islower():
                                surf = surf[0].upper() + surf[1:]
                        else:
                            surf = tw
                        new_out.append(surf)
                    states[pos + L].append((cur_sc, c3, c2, c1, new_out))

    if not states[n]:
        return src_str
    best_beam = max(states[n], key=lambda x: x[0])
    return detokenize(best_beam[4])

def run_dataset(dataset):
    t0 = time.time()
    tr_src, tr_tgt, ev_src, ev_tgt, eval_split = load_mt(dataset)
    model = train_pbsmt(tr_src, tr_tgt, max_phrase_len=4, top_k=6)
    with Pool(16, initializer=_init_mt, initargs=(model,)) as pool:
        hyps = pool.map(translate_sent, ev_src, chunksize=100)

    bleu = float(sacrebleu.corpus_bleu(hyps, [ev_tgt]).score)
    chrf = float(sacrebleu.corpus_chrf(hyps, [ev_tgt]).score)
    elapsed = time.time() - t0

    res = {
        'iteration': 2,
        'category': 'machine_translation',
        'dataset': dataset,
        'method': 'Bidirectional IBM1 + Grow-Diag Phrase Table (len<=4) + 4-gram Stupid Backoff LM + Beam Search',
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
    print(f'[iter2][machine_translation/{dataset}] bleu={bleu:.3f}, chrf={chrf:.3f} ({elapsed:.2f}s)', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
