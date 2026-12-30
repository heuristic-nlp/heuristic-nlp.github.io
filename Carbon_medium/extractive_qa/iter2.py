import collections
import math
import multiprocessing as mp
import os
import re
import sys
import time
import numpy as np
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_TOK_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*|[$€£¥%]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WH_WORDS = {"who", "whom", "whose", "when", "where", "why", "how", "which", "what"}
_NEG_SET = {"not", "no", "never", "neither", "none", "nobody", "nothing", "n't", "cannot", "without"}
_ORD_RE = re.compile(r"^(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|twentieth|twenty|centur\w*)$")
_NUM_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion", "half", "quarter", "dozen",
}

_G_MODEL = None


def tokenize_spans(text):
    out = []
    for m in _TOK_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        stem = low[:5]
        out.append((raw, low, stem, m.start(), m.end()))
    return out


def split_sentences(context):
    sents = []
    start = 0
    for m in _SENT_SPLIT_RE.finditer(context):
        end = m.start()
        if end > start:
            sents.append((context[start:end], start, end))
        start = m.end()
    if start < len(context):
        sents.append((context[start:], start, len(context)))
    return sents if sents else [(context, 0, len(context))]


def extract_question_keys(q_toks, stop):
    lows = [t[1] for t in q_toks]
    if not lows:
        return ("unk", "unk_unk", "unk::unk", "")
    wh_idx = -1
    for i, w in enumerate(lows):
        if w in _WH_WORDS:
            wh_idx = i
            break
    if wh_idx >= 0:
        wh1 = lows[wh_idx]
        nxt = lows[wh_idx + 1] if wh_idx + 1 < len(lows) else "<eos>"
        prev_prep = lows[wh_idx - 1] if wh_idx >= 1 and len(lows[wh_idx - 1]) <= 6 else ""
        wh_bi = f"{prev_prep + '_' if prev_prep in {'in', 'on', 'at', 'by', 'to', 'from', 'of', 'for', 'with', 'under', 'during', 'after', 'before'} else ''}{wh1}_{nxt}"
        head = "none"
        for k in range(wh_idx + 1, min(len(lows), wh_idx + 5)):
            if lows[k] not in stop and lows[k] not in _WH_WORDS:
                head = lows[k][:6]
                break
        wh_head = f"{wh1}::{head}"
    else:
        wh1 = lows[0]
        wh_bi = f"{lows[0]}_{lows[1] if len(lows) > 1 else '<eos>'}"
        wh_head = f"{wh1}::none"
    trail_prep = lows[-1] if lows[-1] in {"in", "on", "at", "by", "to", "from", "of", "for", "with", "about", "into", "under"} else ""
    return (wh1, wh_bi, wh_head, trail_prep)


def token_properties(toks, idx, top_suffixes):
    raw, low, _, _, _ = toks[idx]
    props = []
    if len(low) == 4 and low.isdigit() and ("1000" <= low <= "2099"):
        props.append("YEAR4")
    if any(c.isdigit() for c in raw):
        props.append("HAS_DIG")
    if raw.isdigit() or low in _NUM_WORDS:
        props.append("PURE_NUM")
    if raw in {"$€£¥%"} or any(c in "$€£¥%" for c in raw) or (idx > 0 and toks[idx - 1][0] in "$€£¥%") or (idx + 1 < len(toks) and toks[idx + 1][0] == "%"):
        props.append("CURR_PCT")
    if _ORD_RE.match(low):
        props.append("ORDINAL")
    if raw[0].isupper():
        if idx > 0:
            props.append("MID_CAP")
        else:
            props.append("BOS_CAP")
    if raw.isupper() and any(c.isalpha() for c in raw) and len(raw) >= 2:
        props.append("ALLCAP")
    if raw[0].islower():
        props.append("LOWER")
    if len(low) >= 4:
        s3 = low[-3:]
        if s3 in top_suffixes:
            props.append(f"S3={s3}")
    if idx > 0 and len(toks[idx - 1][1]) <= 6 and toks[idx - 1][1].isalpha():
        pl = toks[idx - 1][1]
        if pl in {"in", "on", "at", "by", "from", "to", "of", "for", "during", "under", "between", "after", "before", "called", "named", "known", "as", "is", "was", "are", "were"}:
            props.append(f"LP={pl}")
    return props


def fit_qa_statistics(train_rows):
    df = collections.Counter()
    stem_df = collections.Counter()
    suf_cnt = collections.Counter()
    n_docs = 0
    total_dl = 0
    seen_ctx = set()

    for r in train_rows:
        ctx = r["context"]
        if ctx not in seen_ctx:
            seen_ctx.add(ctx)
            for s_txt, _, _ in split_sentences(ctx):
                toks = tokenize_spans(s_txt)
                if not toks:
                    continue
                n_docs += 1
                total_dl += len(toks)
                df.update({t[1] for t in toks})
                stem_df.update({t[2] for t in toks})
                for t in toks:
                    if len(t[1]) >= 5 and t[1].isalpha():
                        suf_cnt[t[1][-3:]] += 1
        q_toks = tokenize_spans(r["question"])
        if q_toks:
            n_docs += 1
            df.update({t[1] for t in q_toks})
            stem_df.update({t[2] for t in q_toks})

    idf = {w: math.log((n_docs - c + 0.5) / (c + 0.5) + 1.0) for w, c in df.items()}
    stem_idf = {w: math.log((n_docs - c + 0.5) / (c + 0.5) + 1.0) for w, c in stem_df.items()}
    stop = {w for w, c in df.items() if c > 0.14 * max(1, n_docs)} - _WH_WORDS - _NUM_WORDS - {"$€£¥%"}
    top_suffixes = {s for s, _ in suf_cnt.most_common(120)}
    avgdl = max(12.0, total_dl / max(1, n_docs))

    # Learn empirical question-key -> token-property log-odds & answer length distributions strictly from train.jsonl
    pos_prop = collections.defaultdict(collections.Counter)
    neg_prop = collections.defaultdict(collections.Counter)
    pos_tot = collections.Counter()
    neg_tot = collections.Counter()
    len_cnt = collections.defaultdict(collections.Counter)

    for r in train_rows:
        ans_texts = r["answers"]["text"]
        ans_starts = r["answers"]["answer_start"]
        if not ans_texts or not ans_starts:
            continue
        a_txt = ans_texts[0]
        a_st = ans_starts[0]
        a_en = a_st + len(a_txt)

        q_toks = tokenize_spans(r["question"])
        wh1, wh_bi, wh_head, _ = extract_question_keys(q_toks, stop)

        # Find sentence containing gold answer
        for s_txt, s_off, s_end in split_sentences(r["context"]):
            if s_end < a_st or s_off > a_en:
                continue
            toks = tokenize_spans(s_txt)
            if not toks:
                continue
            in_ans_count = 0
            for idx, (_, _, _, cst, cen) in enumerate(toks):
                gs, ge = s_off + cst, s_off + cen
                is_ans = (ge > a_st and gs < a_en)
                pr = token_properties(toks, idx, top_suffixes)
                if is_ans:
                    in_ans_count += 1
                    for qk in (wh1, wh_bi, wh_head):
                        pos_tot[qk] += 1
                        for p in pr:
                            pos_prop[qk][p] += 1
                else:
                    for qk in (wh1, wh_bi, wh_head):
                        neg_tot[qk] += 1
                        for p in pr:
                            neg_prop[qk][p] += 1
            if 1 <= in_ans_count <= 15:
                len_cnt[wh1][in_ans_count] += 1
                len_cnt[wh_bi][in_ans_count] += 1
            break

    log_odds = {}
    for qk, p_counter in pos_prop.items():
        pt = float(pos_tot[qk])
        nt = float(max(1, neg_tot[qk]))
        if pt < 15:
            continue
        lo_map = {}
        for p, pc in p_counter.items():
            nc = float(neg_prop[qk].get(p, 0))
            if pc + nc < 8:
                continue
            p_pos = (pc + 1.5) / (pt + 3.0)
            p_neg = (nc + 1.5) / (nt + 3.0)
            lo_map[p] = max(-3.0, min(3.0, math.log(p_pos / p_neg)))
        if lo_map:
            log_odds[qk] = lo_map

    len_logprob = {}
    for qk, lc in len_cnt.items():
        tot = sum(lc.values())
        if tot < 20:
            continue
        len_logprob[qk] = {L: math.log((lc.get(L, 0) + 0.5) / (tot + 7.5)) for L in range(1, 16)}

    return {
        "idf": idf,
        "stem_idf": stem_idf,
        "stop": stop,
        "top_suffixes": top_suffixes,
        "avgdl": avgdl,
        "log_odds": log_odds,
        "len_logprob": len_logprob,
    }


def generate_candidates_and_features(context, question, stats, top_k_sents=3, max_span_len=14):
    idf = stats["idf"]
    stem_idf = stats["stem_idf"]
    stop = stats["stop"]
    top_suf = stats["top_suffixes"]
    avgdl = stats["avgdl"]
    log_odds = stats["log_odds"]
    len_lp = stats["len_logprob"]
    def_idf = 5.5

    q_toks = tokenize_spans(question)
    wh1, wh_bi, wh_head, trail_prep = extract_question_keys(q_toks, stop)

    q_content = [t for t in q_toks if t[1] not in stop and t[1] not in _WH_WORDS]
    if not q_content:
        q_content = [t for t in q_toks if t[1] not in _WH_WORDS] or q_toks

    q_low_set = {t[1] for t in q_content}
    q_stem_set = {t[2] for t in q_content}
    q_all_low = {t[1] for t in q_toks}
    q_bigrams = set(zip([t[1] for t in q_toks], [t[1] for t in q_toks[1:]]))
    q_idf_total = sum(idf.get(w, def_idf) for w in q_low_set) + 1e-6
    q_has_neg = any(t[1] in _NEG_SET or t[1].endswith("n't") for t in q_toks)
    q_caps = {t[1] for i, t in enumerate(q_toks) if i > 0 and t[0][0].isupper() and t[1] not in stop}
    q_nums = {t[1] for t in q_toks if any(c.isdigit() for c in t[0]) or t[1] in _NUM_WORDS}

    sents = split_sentences(context)
    k1, b = 1.5, 0.75
    scored_sents = []
    n_sents = max(1, len(sents))

    for s_idx, (s_txt, s_off, s_end) in enumerate(sents):
        toks = tokenize_spans(s_txt)
        if not toks:
            continue
        dl = len(toks)
        tf_low = collections.Counter(t[1] for t in toks)
        tf_stem = collections.Counter(t[2] for t in toks)

        bm25_exact = 0.0
        matched_exact_idf = 0.0
        for w in q_low_set:
            f = tf_low.get(w, 0)
            if f > 0:
                wi = idf.get(w, def_idf)
                bm25_exact += wi * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
                matched_exact_idf += wi

        bm25_stem = 0.0
        matched_stem_idf = 0.0
        for st in q_stem_set:
            f = tf_stem.get(st, 0)
            if f > 0:
                si = stem_idf.get(st, def_idf * 0.8)
                bm25_stem += si * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
                matched_stem_idf += si

        s_bigrams = set(zip([t[1] for t in toks], [t[1] for t in toks[1:]]))
        bg_hits = len(q_bigrams & s_bigrams)
        comb_rank_score = bm25_exact + 0.55 * bm25_stem + 2.2 * bg_hits
        scored_sents.append((
            comb_rank_score, bm25_exact, bm25_stem,
            matched_exact_idf / q_idf_total, matched_stem_idf / max(1e-6, sum(stem_idf.get(s, 4.0) for s in q_stem_set)),
            bg_hits, s_idx / n_sents, s_off, s_end, toks
        ))

    if not scored_sents:
        return [], np.zeros((0, 38), dtype=np.float64), np.zeros(14, dtype=np.float64)

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    top_sents = scored_sents[:top_k_sents]

    lo_wh1 = log_odds.get(wh1, {})
    lo_bi = log_odds.get(wh_bi, {})
    lo_hd = log_odds.get(wh_head, {})
    lp_bi = len_lp.get(wh_bi, len_lp.get(wh1, {}))

    cands = []
    feat_rows = []

    for rank_i, (_, bm_ex, bm_st, cov_ex, cov_st, bg_hits, rel_pos, s_off, _, toks) in enumerate(top_sents):
        n = len(toks)
        # Precompute per-token signals
        t_q_exact = np.zeros(n, dtype=np.float64)
        t_q_stem = np.zeros(n, dtype=np.float64)
        t_novel_idf = np.zeros(n, dtype=np.float64)
        t_lo1 = np.zeros(n, dtype=np.float64)
        t_lobi = np.zeros(n, dtype=np.float64)
        t_lohd = np.zeros(n, dtype=np.float64)
        t_is_cap = np.zeros(n, dtype=bool)
        t_is_num = np.zeros(n, dtype=bool)
        t_is_stop = np.zeros(n, dtype=bool)

        anchor_positions = []
        for k in range(n):
            raw_k, low_k, stem_k, _, _ = toks[k]
            t_is_cap[k] = raw_k[0].isupper()
            t_is_num[k] = any(c.isdigit() for c in raw_k) or (low_k in _NUM_WORDS) or (raw_k in "$€£¥%")
            t_is_stop[k] = (low_k in stop) and not t_is_cap[k] and not t_is_num[k]

            if low_k in q_low_set:
                w_i = idf.get(low_k, def_idf)
                t_q_exact[k] = w_i
                anchor_positions.append((k, w_i))
            elif stem_k in q_stem_set:
                s_i = 0.75 * stem_idf.get(stem_k, def_idf * 0.8)
                t_q_stem[k] = s_i
                anchor_positions.append((k, s_i))
            elif low_k not in stop:
                t_novel_idf[k] = idf.get(low_k, def_idf)

            pr = token_properties(toks, k, top_suf)
            if pr:
                t_lo1[k] = sum(lo_wh1.get(p, 0.0) for p in pr)
                t_lobi[k] = sum(lo_bi.get(p, 0.0) for p in pr)
                t_lohd[k] = sum(lo_hd.get(p, 0.0) for p in pr)

        # Prefix sums for O(1) window queries
        ps_qex = np.concatenate([[0.0], np.cumsum(t_q_exact)])
        ps_qst = np.concatenate([[0.0], np.cumsum(t_q_stem)])
        ps_nov = np.concatenate([[0.0], np.cumsum(t_novel_idf)])
        ps_lo1 = np.concatenate([[0.0], np.cumsum(t_lo1)])
        ps_lobi = np.concatenate([[0.0], np.cumsum(t_lobi)])
        ps_lohd = np.concatenate([[0.0], np.cumsum(t_lohd)])

        def win_sum(ps, a, b_excl):
            a = max(0, a)
            b_excl = min(n, b_excl)
            return float(ps[b_excl] - ps[a]) if b_excl > a else 0.0

        for i in range(n):
            # Prune unlikely start tokens (lowercase stopwords unless short phrase or article before cap)
            if t_is_stop[i] and toks[i][1] not in {"in", "on", "at", "from", "by", "the", "a", "an"}:
                continue
            max_j = min(n, i + max_span_len)
            for j in range(i, max_j):
                if t_is_stop[j]:
                    continue
                L = j - i + 1
                c_st = s_off + toks[i][3]
                c_en = s_off + toks[j][4]
                span_txt = context[c_st:c_en]

                # Internal & boundary features
                in_qex = win_sum(ps_qex, i, j + 1)
                in_qst = win_sum(ps_qst, i, j + 1)
                in_nov = win_sum(ps_nov, i, j + 1)

                l1_q = win_sum(ps_qex, i - 1, i) + win_sum(ps_qst, i - 1, i)
                l3_q = win_sum(ps_qex, i - 3, i) + win_sum(ps_qst, i - 3, i)
                l6_q = win_sum(ps_qex, i - 6, i) + win_sum(ps_qst, i - 6, i)

                r1_q = win_sum(ps_qex, j + 1, j + 2) + win_sum(ps_qst, j + 1, j + 2)
                r3_q = win_sum(ps_qex, j + 1, j + 4) + win_sum(ps_qst, j + 1, j + 4)
                r6_q = win_sum(ps_qex, j + 1, j + 7) + win_sum(ps_qst, j + 1, j + 7)

                # Immediate bigram anchor matches at boundaries
                l_bg_hit = float(i >= 2 and (toks[i - 2][1], toks[i - 1][1]) in q_bigrams)
                r_bg_hit = float(j + 2 < n and (toks[j + 1][1], toks[j + 2][1]) in q_bigrams)
                trail_prep_hit = float(bool(trail_prep) and i >= 1 and toks[i - 1][1] == trail_prep)
                l_exact_qword = float(i >= 1 and toks[i - 1][1] in q_all_low)
                r_exact_qword = float(j + 1 < n and toks[j + 1][1] in q_all_low)

                # Anchor distances & bracketing
                left_dist = 20.0
                right_dist = 20.0
                prox_idf = 0.0
                for ap, aw in anchor_positions:
                    if ap < i:
                        d = i - ap
                        if d < left_dist:
                            left_dist = float(d)
                        prox_idf += aw / (1.0 + 0.4 * d)
                    elif ap > j:
                        d = ap - j
                        if d < right_dist:
                            right_dist = float(d)
                        prox_idf += aw / (1.0 + 0.4 * d)
                bracketed = float(left_dist <= 5.0 and right_dist <= 5.0)

                # Train-learned question-type compatibility
                sum_lo1 = win_sum(ps_lo1, i, j + 1)
                sum_lobi = win_sum(ps_lobi, i, j + 1)
                sum_lohd = win_sum(ps_lohd, i, j + 1)
                max_lobi = float(np.max(t_lobi[i : j + 1]))
                max_lohd = float(np.max(t_lohd[i : j + 1]))
                len_prior = lp_bi.get(L, -3.5)

                # Phrase integrity (penalize chopping multi-word entities or numbers in half!)
                broke_cap_l = float(i > 1 and t_is_cap[i] and t_is_cap[i - 1] and context[s_off + toks[i - 1][4] : c_st].strip() == "")
                broke_cap_r = float(j + 1 < n and t_is_cap[j] and t_is_cap[j + 1] and context[c_en : s_off + toks[j + 1][3]].strip() == "")
                broke_num_l = float(i > 0 and t_is_num[i] and t_is_num[i - 1])
                broke_num_r = float(j + 1 < n and t_is_num[j] and t_is_num[j + 1])

                all_cap_span = float(all(t_is_cap[k] for k in range(i, j + 1)) and not broke_cap_l and not broke_cap_r)
                has_num_span = float(any(t_is_num[k] for k in range(i, j + 1)))
                starts_stop = float(toks[i][1] in stop)
                has_punct_inside = float(any(ch in span_txt for ch in ",;()\""))
                paren_mismatch = float(span_txt.count("(") != span_txt.count(")") or (span_txt.count('"') % 2 != 0))

                feat_rows.append([
                    bm_ex / q_idf_total,
                    bm_st / q_idf_total,
                    cov_ex,
                    cov_st,
                    float(bg_hits),
                    float(rank_i == 0),
                    rel_pos,
                    in_qex / q_idf_total,
                    in_qst / q_idf_total,
                    in_nov / L,
                    math.log1p(in_nov),
                    l1_q / q_idf_total,
                    l3_q / q_idf_total,
                    l6_q / q_idf_total,
                    r1_q / q_idf_total,
                    r3_q / q_idf_total,
                    r6_q / q_idf_total,
                    (l3_q + r3_q) / q_idf_total,
                    l_bg_hit,
                    r_bg_hit,
                    trail_prep_hit,
                    l_exact_qword,
                    r_exact_qword,
                    1.0 / (1.0 + 0.3 * left_dist),
                    1.0 / (1.0 + 0.3 * right_dist),
                    bracketed,
                    prox_idf / q_idf_total,
                    sum_lo1 / L,
                    sum_lobi / L,
                    sum_lohd / L,
                    max_lobi,
                    max_lohd,
                    t_lobi[i],
                    len_prior,
                    broke_cap_l + broke_cap_r,
                    broke_num_l + broke_num_r,
                    all_cap_span,
                    has_num_span - 0.5 * starts_stop - 0.5 * has_punct_inside - 2.0 * paren_mismatch,
                ])
                cands.append((span_txt, c_st, c_en))

    # Passage-level answerability features for SQuAD v2
    best_s = top_sents[0]
    top_toks = best_s[9]
    top_low_set = {t[1] for t in top_toks}
    top_has_neg = any(t[1] in _NEG_SET or t[1].endswith("n't") for t in top_toks)
    unm_q_idfs = [idf.get(w, def_idf) for w in q_low_set if w not in top_low_set and w[:5] not in {t[2] for t in top_toks}]
    max_unm_idf = max(unm_q_idfs) if unm_q_idfs else 0.0
    unm_cap_frac = sum(1 for w in q_caps if w not in top_low_set) / max(1, len(q_caps)) if q_caps else 0.0
    unm_num_frac = sum(1 for w in q_nums if w not in top_low_set) / max(1, len(q_nums)) if q_nums else 0.0
    second_bm = top_sents[1][1] / q_idf_total if len(top_sents) > 1 else 0.0

    ans_passage_feats = np.array([
        best_s[1] / q_idf_total,
        best_s[2] / q_idf_total,
        best_s[3],
        best_s[4],
        float(best_s[5]),
        max_unm_idf / 10.0,
        float(len(unm_q_idfs)) / max(1, len(q_low_set)),
        unm_cap_frac,
        unm_num_frac,
        float(bool(q_caps)),
        float(bool(q_nums)),
        float(q_has_neg != top_has_neg),
        float(q_has_neg),
        (best_s[1] / q_idf_total) - second_bm,
    ], dtype=np.float64)

    if not feat_rows:
        return [("", 0, 0)], np.zeros((1, 38), dtype=np.float64), ans_passage_feats

    return cands, np.asarray(feat_rows, dtype=np.float64), ans_passage_feats


def expand_span_features(F):
    """Adds key nonlinear quadratic interactions + bias in pure NumPy without blowing up dimension."""
    n, d = F.shape
    # Selected key interactions: context overlap x type compatibility, bracketed x compatibility, retrieval x local context
    inter_cols = [
        F[:, 0] * F[:, 17],   # sent_bm25 * local_lr3_overlap
        F[:, 2] * F[:, 28],   # sent_cov * wh_bi_logodds
        F[:, 17] * F[:, 28],  # local_lr3_overlap * wh_bi_logodds
        F[:, 17] * F[:, 29],  # local_lr3_overlap * wh_head_logodds
        F[:, 25] * F[:, 28],  # bracketed * wh_bi_logodds
        F[:, 26] * F[:, 30],  # prox_idf * max_lobi
        F[:, 26] * F[:, 31],  # prox_idf * max_lohd
        F[:, 7] * F[:, 26],   # in_qex * prox_idf
        F[:, 33] * F[:, 28],  # len_prior * wh_bi_logodds
        F[:, 36] * F[:, 28],  # all_cap_span * wh_bi_logodds
        F[:, 11] * F[:, 14],  # l1_q * r1_q
        np.square(F[:, 7]),   # quadratic penalty on question contamination
        np.square(F[:, 2]),   # quadratic coverage
        np.ones(n, dtype=np.float64),
    ]
    return np.hstack([F, np.column_stack(inter_cols)])


def _train_chunk_worker(rows):
    stats = _G_MODEL["stats"]
    D = 52
    A = np.zeros((D, D), dtype=np.float64)
    b = np.zeros(D, dtype=np.float64)
    n_spans = 0

    for r in rows:
        golds = r["answers"]["text"]
        if not golds:
            continue
        g_toks_list = [common.normalize_squad_answer(g).split() for g in golds if common.normalize_squad_answer(g)]
        if not g_toks_list:
            continue
        cands, F_raw, _ = generate_candidates_and_features(r["context"], r["question"], stats)
        if len(cands) == 0 or cands[0][0] == "":
            continue

        y = np.zeros(len(cands), dtype=np.float64)
        g_counters = [(gt, collections.Counter(gt)) for gt in g_toks_list]
        for idx, (stxt, _, _) in enumerate(cands):
            pt = common.normalize_squad_answer(stxt).split()
            if not pt:
                continue
            pc = collections.Counter(pt)
            best = 0.0
            for gt, gc in g_counters:
                same = sum((pc & gc).values())
                if same > 0:
                    f1 = (2.0 * same) / (len(pt) + len(gt))
                    if pt == gt:
                        f1 += 0.15  # bonus for Exact Match boundary precision!
                    if f1 > best:
                        best = f1
            y[idx] = best

        if np.max(y) <= 0.0:
            continue
        Fe = expand_span_features(F_raw)
        A += Fe.T @ Fe
        b += Fe.T @ y
        n_spans += len(cands)
    return A, b, n_spans


def _predict_span_worker(rows):
    stats = _G_MODEL["stats"]
    w_span = _G_MODEL["w_span"]
    out = []
    for r in rows:
        cands, F_raw, ans_p = generate_candidates_and_features(r["context"], r["question"], stats)
        if not cands or cands[0][0] == "":
            out.append(("", -5.0, np.zeros(22, dtype=np.float64)))
            continue
        Fe = expand_span_features(F_raw)
        scores = Fe @ w_span
        best_i = int(np.argmax(scores))
        best_sc = float(scores[best_i])
        best_txt = cands[best_i][0]
        sorted_sc = np.sort(scores)[::-1]
        top5_mean = float(np.mean(sorted_sc[: min(5, len(sorted_sc))]))
        margin = best_sc - (float(sorted_sc[1]) if len(sorted_sc) > 1 else 0.0)
        best_f = F_raw[best_i]
        ans_vec = np.concatenate([
            ans_p,
            [
                best_sc,
                top5_mean,
                margin,
                best_f[17],  # local lr3 overlap
                best_f[28],  # wh_bi logodds
                best_f[29],  # wh_head logodds
                best_f[7],   # question contamination
                1.0,
            ],
        ])
        out.append((best_txt, best_sc, ans_vec))
    return out


def _init_pool(model_dict):
    global _G_MODEL
    _G_MODEL = model_dict


def fit_span_ridge(train_rows, stats, damp=25.0, n_procs=16, max_rows=30000):
    ans_rows = [r for r in train_rows if r["answers"]["text"]]
    if len(ans_rows) > max_rows:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(ans_rows), size=max_rows, replace=False)
        ans_rows = [ans_rows[i] for i in idx]
    chunks = [ans_rows[i::n_procs * 4] for i in range(n_procs * 4)]
    chunks = [c for c in chunks if c]
    with mp.Pool(processes=n_procs, initializer=_init_pool, initargs=({"stats": stats},)) as pool:
        parts = pool.map(_train_chunk_worker, chunks)

    D = 52
    A = sum(p[0] for p in parts)
    b = sum(p[1] for p in parts)
    reg = damp * np.eye(D, dtype=np.float64)
    reg[-1, -1] = 1e-6
    w_span = linalg.solve(A + reg, b, assume_a="pos")
    return w_span


def predict_spans_parallel(rows, stats, w_span, n_procs=8):
    chunks = [rows[i : i + 400] for i in range(0, len(rows), 400)]
    with mp.Pool(processes=n_procs, initializer=_init_pool, initargs=({"stats": stats, "w_span": w_span},)) as pool:
        part_lists = pool.map(_predict_span_worker, chunks)
    return [item for sub in part_lists for item in sub]


def build_ans_poly(X):
    # Quadratic features on the 21 non-bias answerability dimensions + bias
    X_core = X[:, :-1]
    n, d = X_core.shape
    cols = [X_core]
    for i in range(d):
        cols.append(X_core[:, i : i + 1] * X_core[:, i:])
    cols.append(np.ones((n, 1), dtype=np.float64))
    return np.hstack(cols)


def run_qa_dataset(dataset, is_v2=False):
    if common.result_exists(2, "extractive_qa", dataset):
        return
    t0 = time.time()
    n_procs = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    dpath = os.path.join(common.BENCHMARK_ROOT, "extractive_qa", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    eval_rows = common.load_jsonl(os.path.join(dpath, "validation.jsonl"))

    # 1. Carve internal 90/10 split strictly from train.jsonl to tune Ridge damping (and SQuAD v2 answerability classifier + threshold)
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(train_rows))
    n_dev = min(8000, int(0.10 * len(train_rows)))
    dev_set = set(perm[:n_dev].tolist())
    sub_tr = [r for i, r in enumerate(train_rows) if i not in dev_set]
    sub_dv = [r for i, r in enumerate(train_rows) if i in dev_set]

    stats_sub = fit_qa_statistics(sub_tr)
    # Accumulate sufficient statistics A, b once on up to 25k answerable sub_tr rows to sweep damp analytically
    ans_sub_tr = [r for r in sub_tr if r["answers"]["text"]]
    if len(ans_sub_tr) > 25000:
        ans_sub_tr = [ans_sub_tr[i] for i in rng.choice(len(ans_sub_tr), size=25000, replace=False)]
    chunks = [ans_sub_tr[i::n_procs * 4] for i in range(n_procs * 4)]
    chunks = [c for c in chunks if c]
    with mp.Pool(processes=n_procs, initializer=_init_pool, initargs=({"stats": stats_sub},)) as pool:
        parts = pool.map(_train_chunk_worker, chunks)
    A_sub = sum(p[0] for p in parts)
    b_sub = sum(p[1] for p in parts)

    best_damp = 25.0
    best_dev_f1 = -1.0
    ans_dv_only = [r for r in sub_dv if r["answers"]["text"]]
    ans_dv_golds = [r["answers"]["text"] for r in ans_dv_only]
    for damp in [5.0, 25.0, 100.0]:
        reg = damp * np.eye(52, dtype=np.float64)
        reg[-1, -1] = 1e-6
        w_cand = linalg.solve(A_sub + reg, b_sub, assume_a="pos")
        dv_out = predict_spans_parallel(ans_dv_only[:2500], stats_sub, w_cand, n_procs=n_procs)
        f1 = common.eval_squad(ans_dv_golds[:2500], [x[0] for x in dv_out], is_v2=False)["f1"]
        if f1 > best_dev_f1:
            best_dev_f1 = f1
            best_damp = damp
    print(f"  [{dataset} train-dev] best span damp={best_damp} (answerable dev F1={best_dev_f1:.2f})")

    if is_v2:
        reg = best_damp * np.eye(52, dtype=np.float64)
        reg[-1, -1] = 1e-6
        w_sub = linalg.solve(A_sub + reg, b_sub, assume_a="pos")

        # Fit closed-form Ridge Answerability Classifier on sampled sub_tr (22,000 examples) and calibrate threshold on sub_dv
        sample_tr = [sub_tr[i] for i in rng.choice(len(sub_tr), size=min(22000, len(sub_tr)), replace=False)]
        tr_out = predict_spans_parallel(sample_tr, stats_sub, w_sub, n_procs=n_procs)
        X_ans_tr = build_ans_poly(np.vstack([x[2] for x in tr_out]))
        y_ans_tr = np.array([1.0 if r["answers"]["text"] else -1.0 for r in sample_tr], dtype=np.float64)

        D_a = X_ans_tr.shape[1]
        reg_a = 50.0 * np.eye(D_a, dtype=np.float64)
        reg_a[-1, -1] = 1e-6
        w_ans_sub = linalg.solve(X_ans_tr.T @ X_ans_tr + reg_a, X_ans_tr.T @ y_ans_tr, assume_a="pos")

        dv_full_out = predict_spans_parallel(sub_dv, stats_sub, w_sub, n_procs=n_procs)
        X_ans_dv = build_ans_poly(np.vstack([x[2] for x in dv_full_out]))
        ans_scores_dv = X_ans_dv @ w_ans_sub
        dv_golds = [r["answers"]["text"] for r in sub_dv]

        best_th = 0.0
        best_v2_f1 = -1.0
        for th in np.linspace(-0.45, 0.55, 81):
            preds_th = [dv_full_out[i][0] if ans_scores_dv[i] >= th else "" for i in range(len(sub_dv))]
            f1 = common.eval_squad(dv_golds, preds_th, is_v2=True)["f1"]
            if f1 > best_v2_f1:
                best_v2_f1 = f1
                best_th = float(th)
        print(f"  [squad_v2 train-dev] calibrated answerability threshold={best_th:.4f} (dev F1={best_v2_f1:.2f})")

    # 2. Refit on 100% of train.jsonl and evaluate ONCE on official validation.jsonl
    stats_full = fit_qa_statistics(train_rows)
    w_span_full = fit_span_ridge(train_rows, stats_full, damp=best_damp, n_procs=n_procs)

    if is_v2:
        sample_full = [train_rows[i] for i in rng.choice(len(train_rows), size=min(30000, len(train_rows)), replace=False)]
        tr_full_out = predict_spans_parallel(sample_full, stats_full, w_span_full, n_procs=n_procs)
        X_ans_full = build_ans_poly(np.vstack([x[2] for x in tr_full_out]))
        y_ans_full = np.array([1.0 if r["answers"]["text"] else -1.0 for r in sample_full], dtype=np.float64)
        D_a = X_ans_full.shape[1]
        reg_a = 50.0 * np.eye(D_a, dtype=np.float64)
        reg_a[-1, -1] = 1e-6
        w_ans_full = linalg.solve(X_ans_full.T @ X_ans_full + reg_a, X_ans_full.T @ y_ans_full, assume_a="pos")

        ev_out = predict_spans_parallel(eval_rows, stats_full, w_span_full, n_procs=n_procs)
        X_ans_ev = build_ans_poly(np.vstack([x[2] for x in ev_out]))
        ans_scores_ev = X_ans_ev @ w_ans_full
        preds = [ev_out[i][0] if ans_scores_ev[i] >= best_th else "" for i in range(len(eval_rows))]
    else:
        ev_out = predict_spans_parallel(eval_rows, stats_full, w_span_full, n_procs=n_procs)
        preds = [x[0] for x in ev_out]

    golds = [r["answers"]["text"] for r in eval_rows]
    metrics = common.eval_squad(golds, preds, is_v2=is_v2)
    method_desc = (
        "Train-Induced Interrogative-to-Span Log-Odds + Boundary/Phrase-Integrity Closed-Form Ridge Span Scorer"
        + (" + Quadratic Closed-Form Ridge Answerability Classifier" if is_v2 else "")
    )
    common.save_result(
        iteration=2,
        category="extractive_qa",
        dataset=dataset,
        method=method_desc,
        eval_split="validation",
        num_train=len(train_rows),
        num_eval=len(eval_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    run_qa_dataset("squad_v1", is_v2=False)
    run_qa_dataset("squad_v2", is_v2=True)
    run_qa_dataset("adversarial_qa", is_v2=False)
