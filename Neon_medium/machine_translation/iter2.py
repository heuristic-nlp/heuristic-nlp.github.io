#!/usr/bin/env python3
"""Iter 2 (Machine Translation): Fast Int-Encoded Bidirectional IBM1 + Phrase Table (1-4g) + Trigram LM + Monotone DP Decoder."""
import collections, math, re, sys, time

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
    if name == "multi30k_en_de": return r["en"], r["de"]
    if name == "iwslt2017_en_de": return r["translation"]["en"], r["translation"]["de"]
    return r["translation"]["en"], r["translation"]["fr"]

def train_ibm1_fast(pairs, n_iter=4):
    # pairs: list of (src_ids, tgt_ids), include NULL=0 in src
    cooc = collections.defaultdict(set)
    for s, t in pairs:
        for sw in s:
            cooc[sw].update(t)
    t_prob = {sw: {tw: 1.0 / len(ts) for tw in ts} for sw, ts in cooc.items() if ts}
    for _ in range(n_iter):
        cnt = collections.defaultdict(lambda: collections.defaultdict(float))
        tot = collections.defaultdict(float)
        for s, t in pairs:
            for tw in t:
                z = 1e-12
                for sw in s:
                    z += t_prob.get(sw, {}).get(tw, 0.0)
                inv_z = 1.0 / z
                for sw in s:
                    p = t_prob.get(sw, {}).get(tw, 0.0)
                    if p > 0.0:
                        c = p * inv_z
                        cnt[sw][tw] += c
                        tot[sw] += c
        for sw, d in cnt.items():
            inv_t = 1.0 / tot[sw]
            t_prob[sw] = {tw: v * inv_t for tw, v in d.items()}
    return t_prob

def viterbi_align(src, tgt, t_prob):
    # For each tgt pos j, find best src pos i (including slight diagonal prior)
    ls, lt = len(src), len(tgt)
    al = set()
    for j, tw in enumerate(tgt):
        best_i, best_p = 0, -1.0
        exp_i = (j / max(lt, 1)) * ls
        for i, sw in enumerate(src):
            p = t_prob.get(sw, {}).get(tw, 1e-9) * (1.0 / (1.0 + 0.15 * abs(i - exp_i)))
            if p > best_p:
                best_p = p
                best_i = i
        al.add((best_i, j))
    return al

def extract_phrases(src, tgt, align_set, max_len=4):
    # Standard phrase extraction from symmetrized alignment
    ls, lt = len(src), len(tgt)
    s2t = collections.defaultdict(list)
    t2s = collections.defaultdict(list)
    for i, j in align_set:
        s2t[i].append(j)
        t2s[j].append(i)
    phrases = []
    for i1 in range(ls):
        min_j, max_j = 10**9, -1
        for i2 in range(i1, min(ls, i1 + max_len)):
            for j in s2t[i2]:
                if j < min_j: min_j = j
                if j > max_j: max_j = j
            if max_j < min_j or (max_j - min_j + 1) > max_len:
                continue
            # Check consistency: all aligned src words in [min_j..max_j] fall in [i1..i2]
            ok = True
            for j in range(min_j, max_j + 1):
                for i_check in t2s[j]:
                    if i_check < i1 or i_check > i2:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                phrases.append((tuple(src[i1:i2+1]), tuple(tgt[min_j:max_j+1])))
    return phrases

class TrigramLM:
    def __init__(self, sents):
        self.c1 = collections.Counter()
        self.c2 = collections.Counter()
        self.c3 = collections.Counter()
        self.tot = 0
        for s in sents:
            seq = ["<s>", "<s>"] + s + ["</s>"]
            for i in range(2, len(seq)):
                w0, w1, w2 = seq[i-2], seq[i-1], seq[i]
                self.c1[w2] += 1
                self.c2[(w1, w2)] += 1
                self.c3[(w0, w1, w2)] += 1
                self.tot += 1
        self.c2_ctx = collections.Counter()
        for (w1, _), v in self.c2.items():
            self.c2_ctx[w1] += v
        self.c3_ctx = collections.Counter()
        for (w0, w1, _), v in self.c3.items():
            self.c3_ctx[(w0, w1)] += v
        self.V = len(self.c1) + 1

    def logprob(self, w0, w1, w2):
        p1 = (self.c1[w2] + 0.5) / (self.tot + 0.5 * self.V)
        d2 = self.c2_ctx[w1]
        p2 = (self.c2[(w1, w2)] / d2) if d2 > 0 else p1
        d3 = self.c3_ctx[(w0, w1)]
        p3 = (self.c3[(w0, w1, w2)] / d3) if d3 > 0 else p2
        return math.log(0.60 * p3 + 0.30 * p2 + 0.10 * p1 + 1e-12)

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("machine_translation", name)

    # Cap IBM1 training to 80k pairs for speed, use ALL train pairs for LM!
    all_pairs = []
    all_tgt_lm = []
    for r in train_rows:
        s, t = get_pair(r, name)
        st, tt = [w.lower() for w in tokenize(s)], [w.lower() for w in tokenize(t)]
        if st and tt:
            all_tgt_lm.append(tt)
            if len(st) <= 45 and len(tt) <= 45:
                all_pairs.append((st, tt))

    lm = TrigramLM(all_tgt_lm)
    align_pairs = all_pairs[:80000]

    # Int-encode vocab for fast IBM1
    s2i, t2i = {}, {}
    int_pairs_f, int_pairs_b = [], []
    for st, tt in align_pairs:
        si = [s2i.setdefault(w, len(s2i)) for w in st]
        ti = [t2i.setdefault(w, len(t2i)) for w in tt]
        int_pairs_f.append((si, ti))
        int_pairs_b.append((ti, si))

    tp_f = train_ibm1_fast(int_pairs_f, n_iter=4)
    tp_b = train_ibm1_fast(int_pairs_b, n_iter=4)

    # Extract phrase table from union/intersect symmetrized alignments
    phrase_cnt = collections.defaultdict(collections.Counter)
    for (st, tt), (si, ti) in zip(align_pairs, int_pairs_f):
        al_f = viterbi_align(si, ti, tp_f)
        al_b = {(i, j) for (j, i) in viterbi_align(ti, si, tp_b)}
        inter = al_f & al_b
        # Grow-diag: add neighboring points from union
        union = al_f | al_b
        aligned_s = {i for i, _ in inter}
        aligned_t = {j for _, j in inter}
        al = set(inter)
        for (i, j) in union - al:
            if i not in aligned_s or j not in aligned_t:
                al.add((i, j))
                aligned_s.add(i)
                aligned_t.add(j)
        for sp, tp in extract_phrases(st, tt, al, max_len=4):
            phrase_cnt[sp][tp] += 1

    # Keep top-6 translations per source phrase with smoothed log-prob
    phrase_table = {}
    for sp, ctr in phrase_cnt.items():
        tot = sum(ctr.values())
        if len(sp) > 1 and tot < 2:
            continue
        top = ctr.most_common(6)
        phrase_table[sp] = [(tp, math.log((c + 0.2) / (tot + 0.2 * len(ctr)))) for tp, c in top]

    # Monotone beam-DP phrase decoder with Trigram LM
    BEAM = 12
    hyps, refs = [], []
    for r in eval_rows:
        s, t = get_pair(r, name)
        refs.append(t)
        raw_s = tokenize(s)
        low_s = [w.lower() for w in raw_s]
        L = len(low_s)
        # beams[pos] = dict of (w0, w1) -> (score, out_toks)
        beams = [{} for _ in range(L + 1)]
        beams[0][("<s>", "<s>")] = (0.0, [])

        for i in range(L):
            if not beams[i]:
                continue
            # Prune beam at position i
            states = sorted(beams[i].items(), key=lambda x: x[1][0], reverse=True)[:BEAM]
            for (w0, w1), (sc, out) in states:
                matched_any = False
                for span in range(1, min(5, L - i + 1)):
                    sp = tuple(low_s[i:i + span])
                    cands = phrase_table.get(sp)
                    if not cands:
                        continue
                    matched_any = True
                    for tp, p_log in cands:
                        lm_sc = 0.0
                        cw0, cw1 = w0, w1
                        for tw in tp:
                            lm_sc += lm.logprob(cw0, cw1, tw)
                            cw0, cw1 = cw1, tw
                        # Reward longer phrases slightly + word penalty
                        nsc = sc + 1.0 * p_log + 0.55 * lm_sc + 0.35 * (span - 1)
                        key = (cw0, cw1)
                        prev = beams[i + span].get(key)
                        if prev is None or nsc > prev[0]:
                            beams[i + span][key] = (nsc, out + list(tp))
                if not matched_any:
                    tw = raw_s[i]
                    lm_sc = lm.logprob(w0, w1, tw.lower())
                    nsc = sc - 5.0 + 0.55 * lm_sc
                    key = (w1, tw.lower())
                    prev = beams[i + 1].get(key)
                    if prev is None or nsc > prev[0]:
                        beams[i + 1][key] = (nsc, out + [tw])

        # Add EOS LM score
        best_out = []
        best_sc = -1e18
        for (w0, w1), (sc, out) in beams[L].items():
            fsc = sc + 0.55 * lm.logprob(w0, w1, "</s>")
            if fsc > best_sc:
                best_sc = fsc
                best_out = out
        if best_out and raw_s and raw_s[0][0].isupper():
            best_out[0] = best_out[0][0].upper() + best_out[0][1:]
        hyps.append(detokenize(best_out))

    metrics = evaluate_mt(hyps, refs)
    save_hl_result(2, "machine_translation", name, "Bidir IBM1 + Phrase Table(1-4g) + Trigram LM + Beam DP Decoder", eval_split, len(train_rows), len(eval_rows), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]:
        run_dataset(ds)
