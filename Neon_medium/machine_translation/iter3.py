#!/usr/bin/env python3
"""Iter 3 (Machine Translation): Bidir IBM2 + 4-Feature Phrase Table(1-5g) + Truecaser + Local-Swap Beam Decoder + Dev Weight Tuning."""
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

def train_ibm2_fast(pairs, n_ibm1=3, n_ibm2=2):
    cooc = collections.defaultdict(set)
    for s, t in pairs:
        for sw in s:
            cooc[sw].update(t)
    t_prob = {sw: {tw: 1.0 / len(ts) for tw in ts} for sw, ts in cooc.items() if ts}
    for it in range(n_ibm1 + n_ibm2):
        use_pos = (it >= n_ibm1)
        cnt = collections.defaultdict(lambda: collections.defaultdict(float))
        tot = collections.defaultdict(float)
        for s, t in pairs:
            ls, lt = len(s), len(t)
            for j, tw in enumerate(t):
                exp_i = (j / max(lt, 1)) * ls
                z = 1e-12
                scores = []
                for i, sw in enumerate(s):
                    p = t_prob.get(sw, {}).get(tw, 0.0)
                    if use_pos and p > 0.0:
                        p *= math.exp(-0.25 * abs(i - exp_i))
                    scores.append(p)
                    z += p
                inv_z = 1.0 / z
                for i, sw in enumerate(s):
                    p = scores[i]
                    if p > 0.0:
                        c = p * inv_z
                        cnt[sw][tw] += c
                        tot[sw] += c
        for sw, d in cnt.items():
            inv_t = 1.0 / tot[sw]
            t_prob[sw] = {tw: v * inv_t for tw, v in d.items()}
    return t_prob

def viterbi_align(src, tgt, t_prob):
    ls, lt = len(src), len(tgt)
    al = set()
    for j, tw in enumerate(tgt):
        best_i, best_p = 0, -1.0
        exp_i = (j / max(lt, 1)) * ls
        for i, sw in enumerate(src):
            p = t_prob.get(sw, {}).get(tw, 1e-9) * math.exp(-0.25 * abs(i - exp_i))
            if p > best_p:
                best_p = p
                best_i = i
        al.add((best_i, j))
    return al

def extract_phrases(src, tgt, align_set, max_len=5):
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
            ok = True
            for j in range(min_j, max_j + 1):
                for ic in t2s[j]:
                    if ic < i1 or ic > i2:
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
        for (w1, _), v in self.c2.items(): self.c2_ctx[w1] += v
        self.c3_ctx = collections.Counter()
        for (w0, w1, _), v in self.c3.items(): self.c3_ctx[(w0, w1)] += v
        self.V = len(self.c1) + 1

    def logprob(self, w0, w1, w2):
        p1 = (self.c1[w2] + 0.3) / (self.tot + 0.3 * self.V)
        d2 = self.c2_ctx[w1]
        p2 = (max(self.c2[(w1, w2)] - 0.5, 0.0) / d2 + 0.5 * p1) if d2 > 0 else p1
        d3 = self.c3_ctx[(w0, w1)]
        p3 = (max(self.c3[(w0, w1, w2)] - 0.5, 0.0) / d3 + 0.5 * p2) if d3 > 0 else p2
        return math.log(0.65 * p3 + 0.25 * p2 + 0.10 * p1 + 1e-12)

def decode_sentence(raw_s, phrase_table, lm, truecase, w_lm, w_wp, w_swap, beam=10):
    low_s = [w.lower() for w in raw_s]
    L = len(low_s)
    beams = [{} for _ in range(L + 1)]
    beams[0][("<s>", "<s>")] = (0.0, [])

    def get_cands(i, span):
        sp = tuple(low_s[i:i + span])
        c = phrase_table.get(sp)
        if c: return c
        if span == 1:
            return [((raw_s[i].lower(),), -5.0)]
        return []

    for i in range(L):
        if not beams[i]:
            continue
        states = sorted(beams[i].items(), key=lambda x: x[1][0], reverse=True)[:beam]
        for (w0, w1), (sc, out) in states:
            # 1) Monotone phrase steps (span 1..5)
            for span in range(1, min(6, L - i + 1)):
                for tp, p_sc in get_cands(i, span):
                    lm_sc = 0.0
                    cw0, cw1 = w0, w1
                    for tw in tp:
                        lm_sc += lm.logprob(cw0, cw1, tw)
                        cw0, cw1 = cw1, tw
                    nsc = sc + p_sc + w_lm * lm_sc + w_wp * len(tp) + 0.25 * (span - 1)
                    key = (cw0, cw1)
                    prev = beams[i + span].get(key)
                    if prev is None or nsc > prev[0]:
                        beams[i + span][key] = (nsc, out + list(tp))

            # 2) Local adjacent-phrase swap (handles En->Fr adj/noun & En->De local inversion!)
            if i + 2 <= L:
                for s1 in (1, 2):
                    for s2 in (1, 2):
                        if i + s1 + s2 > L:
                            continue
                        c1 = get_cands(i, s1)[:2]
                        c2 = get_cands(i + s1, s2)[:2]
                        for tp2, p2 in c2:
                            for tp1, p1 in c1:
                                comb = tp2 + tp1
                                lm_sc = 0.0
                                cw0, cw1 = w0, w1
                                for tw in comb:
                                    lm_sc += lm.logprob(cw0, cw1, tw)
                                    cw0, cw1 = cw1, tw
                                nsc = sc + p1 + p2 + w_lm * lm_sc + w_wp * len(comb) - w_swap
                                key = (cw0, cw1)
                                prev = beams[i + s1 + s2].get(key)
                                if prev is None or nsc > prev[0]:
                                    beams[i + s1 + s2][key] = (nsc, out + list(comb))

    best_out, best_sc = [], -1e18
    for (w0, w1), (sc, out) in beams[L].items():
        fsc = sc + w_lm * lm.logprob(w0, w1, "</s>")
        if fsc > best_sc:
            best_sc = fsc
            best_out = out

    # Truecase restoration (learned strictly from target train corpus!)
    tc_out = []
    for idx, tok in enumerate(best_out):
        tc = truecase.get(tok, tok)
        if idx == 0 and tc:
            tc = tc[0].upper() + tc[1:]
        tc_out.append(tc)
    return detokenize(tc_out)

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("machine_translation", name)

    # Carve 200 internal dev sentences from train_rows for leak-free decoder weight tuning
    dev_rows = train_rows[-200:]
    tr_use = train_rows[:-200]

    all_pairs = []
    all_tgt_lm = []
    case_cnt = collections.defaultdict(collections.Counter)
    for r in tr_use:
        s, t = get_pair(r, name)
        st_raw, tt_raw = tokenize(s), tokenize(t)
        for idx, tok in enumerate(tt_raw):
            # Ignore sentence-initial capitalization when learning truecase
            if idx > 0 or tok.islower():
                case_cnt[tok.lower()][tok] += 1
        st, tt = [w.lower() for w in st_raw], [w.lower() for w in tt_raw]
        if st and tt:
            all_tgt_lm.append(tt)
            if len(st) <= 45 and len(tt) <= 45:
                all_pairs.append((st, tt))

    truecase = {wl: ctr.most_common(1)[0][0] for wl, ctr in case_cnt.items()}
    lm = TrigramLM(all_tgt_lm)
    align_pairs = all_pairs[:90000]

    s2i, t2i = {}, {}
    int_f, int_b = [], []
    for st, tt in align_pairs:
        si = [s2i.setdefault(w, len(s2i)) for w in st]
        ti = [t2i.setdefault(w, len(t2i)) for w in tt]
        int_f.append((si, ti))
        int_b.append((ti, si))

    tp_f = train_ibm2_fast(int_f, n_ibm1=3, n_ibm2=2)
    tp_b = train_ibm2_fast(int_b, n_ibm1=3, n_ibm2=2)

    # Extract phrases + compute forward P(e|f), backward P(f|e), and lexical score
    f_cnt = collections.defaultdict(collections.Counter)
    e_tot = collections.Counter()
    for (st, tt), (si, ti) in zip(align_pairs, int_f):
        al_f = viterbi_align(si, ti, tp_f)
        al_b = {(i, j) for (j, i) in viterbi_align(ti, si, tp_b)}
        inter = al_f & al_b
        union = al_f | al_b
        as_set = {i for i, _ in inter}
        at_set = {j for _, j in inter}
        al = set(inter)
        for (i, j) in union - al:
            if i not in as_set or j not in at_set:
                al.add((i, j))
                as_set.add(i)
                at_set.add(j)
        for sp, tp in extract_phrases(st, tt, al, max_len=5):
            f_cnt[sp][tp] += 1
            e_tot[tp] += 1

    phrase_table = {}
    for sp, ctr in f_cnt.items():
        tot_f = sum(ctr.values())
        if len(sp) > 1 and tot_f < 2:
            continue
        scored = []
        for tp, c in ctr.most_common(12):
            p_ef = math.log((c + 0.2) / (tot_f + 0.2 * len(ctr)))
            p_fe = math.log((c + 0.2) / (e_tot[tp] + 0.2))
            # Lexical translation score avg
            lex_sc = 0.0
            for tw in tp:
                tid = t2i.get(tw)
                best_lp = 1e-6
                if tid is not None:
                    for sw in sp:
                        sid = s2i.get(sw)
                        if sid is not None:
                            lp = tp_f.get(sid, {}).get(tid, 0.0)
                            if lp > best_lp: best_lp = lp
                lex_sc += math.log(best_lp)
            lex_sc /= max(len(tp), 1)
            comb_sc = 0.60 * p_ef + 0.40 * p_fe + 0.25 * lex_sc
            scored.append((tp, comb_sc))
        scored.sort(key=lambda x: x[1], reverse=True)
        phrase_table[sp] = scored[:6]

    # Tune (w_lm, w_wp, w_swap) strictly on internal dev_rows!
    best_cfg, best_dev_bleu = (0.45, 0.8, 1.2), -1.0
    dev_srcs = [tokenize(get_pair(r, name)[0]) for r in dev_rows]
    dev_refs = [get_pair(r, name)[1] for r in dev_rows]
    for cfg in [(0.35, 0.4, 1.2), (0.45, 0.9, 1.0), (0.55, 1.4, 0.8), (0.40, 1.2, 1.5)]:
        hyps_d = [decode_sentence(rs, phrase_table, lm, truecase, *cfg, beam=8) for rs in dev_srcs]
        b = evaluate_mt(hyps_d, dev_refs)["bleu"]
        if b > best_dev_bleu:
            best_dev_bleu = b
            best_cfg = cfg

    # Decode held-out eval_rows
    hyps, refs = [], []
    for r in eval_rows:
        s, t = get_pair(r, name)
        refs.append(t)
        hyps.append(decode_sentence(tokenize(s), phrase_table, lm, truecase, *best_cfg, beam=10))

    metrics = evaluate_mt(hyps, refs)
    save_hl_result(3, "machine_translation", name, "Bidir IBM2 + 4-Feat PhraseTable(1-5g) + Truecaser + Local-Swap Beam Decoder", eval_split, len(train_rows), len(eval_rows), metrics, time.time() - t0, notes=f"dev_cfg={best_cfg}, dev_bleu={best_dev_bleu:.2f}")

if __name__ == "__main__":
    for ds in ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"]:
        run_dataset(ds)
