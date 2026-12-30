import collections
import math
import multiprocessing as mp
import os
import re
import sys
import time
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import lsqr
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction import FeatureHasher

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_TOK_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*|[$€£¥%]|[.,!?;:()\"—–]")
_WORD_CHECK_RE = re.compile(r"^[A-Za-z0-9$€£¥%]")
_WH_WORDS = {"who", "whom", "whose", "when", "where", "why", "how", "which", "what"}
_NEG_SET = {"not", "no", "never", "neither", "none", "nobody", "nothing", "n't", "cannot", "without"}
_ORD_RE = re.compile(r"^(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|twentieth|twenty|centur\w*)$")
_NUM_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion", "half", "quarter", "dozen",
}
_ABBREV_SET = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "no", "fig", "inc", "ltd", "co", "corp", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "ca", "cf", "al", "ed", "vol", "rev", "gen", "col", "lt", "rep", "sen", "gov", "pres", "prof", "mt", "ft"}

_G_CTX = None


def tokenize_passage(text):
    """
    Tokenizes the full passage as a single contiguous token stream (fixing abbreviation splitting like 'St. Bernadette' or 'U.S.')
    while assigning each word token a smooth sentence index `sent_id`!
    """
    all_m = list(_TOK_RE.finditer(text))
    words = []
    sent_id = 0
    n_m = len(all_m)
    for idx, m in enumerate(all_m):
        raw = m.group(0)
        if _WORD_CHECK_RE.match(raw):
            low = raw.lower()
            words.append((raw, low, low[:5], m.start(), m.end(), sent_id))
        else:
            if raw in {".", "!", "?"}:
                # Check if abbreviation (single uppercase initial or known abbrev like St., U.S., Dr.)
                prev_low = all_m[idx - 1].group(0).lower() if idx > 0 else ""
                next_is_lower = (idx + 1 < n_m and all_m[idx + 1].group(0)[0].islower())
                is_abbrev = (len(prev_low) == 1 and prev_low.isalpha()) or (prev_low in _ABBREV_SET) or next_is_lower
                if not is_abbrev:
                    sent_id += 1
    return words, max(1, sent_id + 1)


def extract_question_info(q_toks, stop):
    lows = [t[1] for t in q_toks]
    if not lows:
        return ("unk", "unk_unk", "unk::unk", "", "none")
    wh_idx = -1
    for i, w in enumerate(lows):
        if w in _WH_WORDS:
            wh_idx = i
            break
    if wh_idx >= 0:
        wh1 = lows[wh_idx]
        nxt = lows[wh_idx + 1] if wh_idx + 1 < len(lows) else "<eos>"
        prev_prep = lows[wh_idx - 1] if wh_idx >= 1 and lows[wh_idx - 1] in {"in", "on", "at", "by", "to", "from", "of", "for", "with", "under", "during", "after", "before"} else ""
        wh_bi = f"{prev_prep + '_' if prev_prep else ''}{wh1}_{nxt}"
        head = "none"
        for k in range(wh_idx + 1, min(len(lows), wh_idx + 5)):
            if lows[k] not in stop and lows[k] not in _WH_WORDS:
                head = lows[k][:7]
                break
        wh_head = f"{wh1}::{head}"
    else:
        wh1 = lows[0]
        wh_bi = f"{lows[0]}_{lows[1] if len(lows) > 1 else '<eos>'}"
        wh_head = f"{wh1}::none"
        head = "none"
    trail_prep = lows[-1] if lows[-1] in {"in", "on", "at", "by", "to", "from", "of", "for", "with", "about", "into", "under"} else ""
    return (wh1, wh_bi, wh_head, trail_prep, head)


def tok_shape_tag(raw, low, is_sent_start):
    if len(low) == 4 and low.isdigit() and ("1000" <= low <= "2099"):
        return "YEAR4"
    if raw.isdigit() or low in _NUM_WORDS:
        return "NUM"
    if any(c.isdigit() for c in raw):
        return "ALNUM_DIG"
    if any(c in "$€£¥%" for c in raw):
        return "SYM_NUM"
    if _ORD_RE.match(low):
        return "ORD"
    if raw.isupper() and any(c.isalpha() for c in raw) and len(raw) >= 2:
        return "ALLCAP"
    if raw[0].isupper():
        return "BOSCAP" if is_sent_start else "MIDCAP"
    return "LOW"


def token_properties(toks, idx, top_suffixes):
    raw, low, _, _, _, sid = toks[idx]
    is_sstart = (idx == 0 or toks[idx - 1][5] != sid)
    props = [tok_shape_tag(raw, low, is_sstart)]
    if any(c.isdigit() for c in raw) or low in _NUM_WORDS:
        props.append("ANY_NUM")
    if (idx > 0 and any(c in "$€£¥%" for c in toks[idx - 1][0])) or (idx + 1 < len(toks) and toks[idx + 1][0] == "%"):
        props.append("ADJ_CURR_PCT")
    if raw[0].isupper() and not is_sstart:
        props.append("TRUE_PROPER")
    if len(low) >= 4 and low[-3:] in top_suffixes:
        props.append(f"S3={low[-3:]}")
    if idx > 0 and toks[idx - 1][5] == sid:
        pl = toks[idx - 1][1]
        if pl in {"in", "on", "at", "by", "from", "to", "of", "for", "during", "under", "between", "after", "before", "called", "named", "known", "as", "is", "was", "are", "were"}:
            props.append(f"LP={pl}")
    return props


def fit_qa_statistics(train_rows):
    df = collections.Counter()
    stem_df = collections.Counter()
    suf_cnt = collections.Counter()
    n_sents_tot = 0
    total_toks = 0
    seen_ctx = set()

    for r in train_rows:
        ctx = r["context"]
        if ctx not in seen_ctx:
            seen_ctx.add(ctx)
            toks, n_s = tokenize_passage(ctx)
            if toks:
                by_s = collections.defaultdict(list)
                for t in toks:
                    by_s[t[5]].append(t)
                    if len(t[1]) >= 5 and t[1].isalpha():
                        suf_cnt[t[1][-3:]] += 1
                for s_toks in by_s.values():
                    n_sents_tot += 1
                    total_toks += len(s_toks)
                    df.update({t[1] for t in s_toks})
                    stem_df.update({t[2] for t in s_toks})
        q_toks, _ = tokenize_passage(r["question"])
        if q_toks:
            n_sents_tot += 1
            df.update({t[1] for t in q_toks})
            stem_df.update({t[2] for t in q_toks})

    idf = {w: math.log((n_sents_tot - c + 0.5) / (c + 0.5) + 1.0) for w, c in df.items()}
    stem_idf = {w: math.log((n_sents_tot - c + 0.5) / (c + 0.5) + 1.0) for w, c in stem_df.items()}
    stop = {w for w, c in df.items() if c > 0.14 * max(1, n_sents_tot)} - _WH_WORDS - _NUM_WORDS - set("$€£¥%")
    top_suffixes = {s for s, _ in suf_cnt.most_common(140)}
    avgdl = max(12.0, total_toks / max(1, n_sents_tot))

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
        a_st = ans_starts[0]
        a_en = a_st + len(ans_texts[0])
        toks, _ = tokenize_passage(r["context"])
        if not toks:
            continue
        q_toks, _ = tokenize_passage(r["question"])
        wh1, wh_bi, wh_head, _, _ = extract_question_info(q_toks, stop)

        # Locate answer sentence_id
        ans_sids = {t[5] for t in toks if t[4] > a_st and t[3] < a_en}
        if not ans_sids:
            continue
        in_ans_count = 0
        for idx, t in enumerate(toks):
            if t[5] not in ans_sids:
                continue
            is_ans = (t[4] > a_st and t[3] < a_en)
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
        if 1 <= in_ans_count <= 16:
            len_cnt[wh1][in_ans_count] += 1
            len_cnt[wh_bi][in_ans_count] += 1

    log_odds = {}
    for qk, p_counter in pos_prop.items():
        pt = float(pos_tot[qk])
        nt = float(max(1, neg_tot[qk]))
        if pt < 12:
            continue
        lo_map = {}
        for p, pc in p_counter.items():
            nc = float(neg_prop[qk].get(p, 0))
            if pc + nc < 6:
                continue
            p_pos = (pc + 1.5) / (pt + 3.0)
            p_neg = (nc + 1.5) / (nt + 3.0)
            lo_map[p] = max(-3.2, min(3.2, math.log(p_pos / p_neg)))
        if lo_map:
            log_odds[qk] = lo_map

    len_logprob = {}
    for qk, lc in len_cnt.items():
        tot = sum(lc.values())
        if tot >= 15:
            len_logprob[qk] = {L: math.log((lc.get(L, 0) + 0.5) / (tot + 8.0)) for L in range(1, 17)}

    return {
        "idf": idf,
        "stem_idf": stem_idf,
        "stop": stop,
        "top_suffixes": top_suffixes,
        "avgdl": avgdl,
        "log_odds": log_odds,
        "len_logprob": len_logprob,
    }


def char_ngrams4(s):
    if len(s) < 4:
        return {s} if s else set()
    return {s[i : i + 4] for i in range(len(s) - 3)}


def generate_passage_candidates(context, question, stats, top_k_sents=3, max_span_len=15):
    """
    Operates over the CONTIGUOUS full-passage token stream (no brittle abbreviation splitting!),
    extracting BOTH 44 dense numerical features AND lexicalized sparse boundary/compatibility strings!
    """
    idf = stats["idf"]
    stem_idf = stats["stem_idf"]
    stop = stats["stop"]
    top_suf = stats["top_suffixes"]
    avgdl = stats["avgdl"]
    log_odds = stats["log_odds"]
    len_lp = stats["len_logprob"]
    def_idf = 5.5

    toks, n_sents = tokenize_passage(context)
    q_toks, _ = tokenize_passage(question)
    if not toks or not q_toks:
        return [], np.zeros((0, 44), dtype=np.float64), [], np.zeros(14, dtype=np.float64)

    wh1, wh_bi, wh_head, trail_prep, q_head_word = extract_question_info(q_toks, stop)
    q_content = [t for t in q_toks if t[1] not in stop and t[1] not in _WH_WORDS]
    if not q_content:
        q_content = [t for t in q_toks if t[1] not in _WH_WORDS] or q_toks

    q_low_set = {t[1] for t in q_content}
    q_stem_set = {t[2] for t in q_content}
    q_all_low = {t[1] for t in q_toks}
    q_bigrams = set(zip([t[1] for t in q_toks], [t[1] for t in q_toks[1:]]))
    q_char4 = set()
    for t in q_content:
        if len(t[1]) >= 4:
            q_char4.update(char_ngrams4(t[1]))

    q_idf_total = sum(idf.get(w, def_idf) for w in q_low_set) + 1e-6
    q_stem_idf_tot = sum(stem_idf.get(s, 4.0) for s in q_stem_set) + 1e-6
    q_has_neg = any(t[1] in _NEG_SET or t[1].endswith("n't") for t in q_toks)
    q_caps = {t[1] for i, t in enumerate(q_toks) if i > 0 and t[0][0].isupper() and t[1] not in stop}
    q_nums = {t[1] for t in q_toks if any(c.isdigit() for c in t[0]) or t[1] in _NUM_WORDS}

    # Group tokens by soft sentence_id for BM25 ranking while retaining contiguous passage indices!
    sent_ranges = collections.defaultdict(list)
    for idx, t in enumerate(toks):
        sent_ranges[t[5]].append(idx)

    k1, b = 1.5, 0.75
    sent_meta = {}
    ranked_sids = []
    for sid, idxs in sent_ranges.items():
        dl = len(idxs)
        tf_low = collections.Counter(toks[k][1] for k in idxs)
        tf_stem = collections.Counter(toks[k][2] for k in idxs)
        bm_ex, m_ex = 0.0, 0.0
        for w in q_low_set:
            f = tf_low.get(w, 0)
            if f > 0:
                wi = idf.get(w, def_idf)
                bm_ex += wi * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
                m_ex += wi
        bm_st, m_st = 0.0, 0.0
        for st in q_stem_set:
            f = tf_stem.get(st, 0)
            if f > 0:
                si = stem_idf.get(st, def_idf * 0.8)
                bm_st += si * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
                m_st += si
        # Fuzzy char-4gram overlap (crucial for AdversarialQA typos like "benifts", "barrir"!)
        s_c4 = set()
        for k in idxs:
            if len(toks[k][1]) >= 4 and toks[k][1] not in stop:
                s_c4.update(char_ngrams4(toks[k][1]))
        c4_rec = len(q_char4 & s_c4) / max(1, len(q_char4)) if q_char4 else 0.0

        s_bg = set(zip([toks[k][1] for k in idxs], [toks[k][1] for k in idxs[1:]]))
        bg_hits = len(q_bigrams & s_bg)
        comb_sc = bm_ex + 0.55 * bm_st + 4.0 * c4_rec + 2.2 * bg_hits
        sent_meta[sid] = (comb_sc, bm_ex, bm_st, m_ex / q_idf_total, m_st / q_stem_idf_tot, c4_rec, bg_hits, sid / n_sents, idxs)
        ranked_sids.append((comb_sc, sid))

    ranked_sids.sort(reverse=True)
    active_sids = {sid for _, sid in ranked_sids[:top_k_sents]}
    sid_rank = {sid: r_i for r_i, (_, sid) in enumerate(ranked_sids)}

    N = len(toks)
    lo_wh1 = log_odds.get(wh1, {})
    lo_bi = log_odds.get(wh_bi, {})
    lo_hd = log_odds.get(wh_head, {})
    lp_bi = len_lp.get(wh_bi, len_lp.get(wh1, {}))

    t_qex = np.zeros(N, dtype=np.float64)
    t_qst = np.zeros(N, dtype=np.float64)
    t_qc4 = np.zeros(N, dtype=np.float64)
    t_nov = np.zeros(N, dtype=np.float64)
    t_lo1 = np.zeros(N, dtype=np.float64)
    t_lobi = np.zeros(N, dtype=np.float64)
    t_lohd = np.zeros(N, dtype=np.float64)
    t_iscap = np.zeros(N, dtype=bool)
    t_isnum = np.zeros(N, dtype=bool)
    t_isstop = np.zeros(N, dtype=bool)
    t_shapes = []
    anchors = []

    for k in range(N):
        raw_k, low_k, stem_k, _, _, sid_k = toks[k]
        is_sstart = (k == 0 or toks[k - 1][5] != sid_k)
        sh_tag = tok_shape_tag(raw_k, low_k, is_sstart)
        t_shapes.append(sh_tag)
        t_iscap[k] = raw_k[0].isupper()
        t_isnum[k] = any(c.isdigit() for c in raw_k) or (low_k in _NUM_WORDS) or any(c in "$€£¥%" for c in raw_k)
        t_isstop[k] = (low_k in stop) and not t_iscap[k] and not t_isnum[k]

        if low_k in q_low_set:
            wi = idf.get(low_k, def_idf)
            t_qex[k] = wi
            anchors.append((k, wi))
        elif stem_k in q_stem_set:
            si = 0.80 * stem_idf.get(stem_k, def_idf * 0.8)
            t_qst[k] = si
            anchors.append((k, si))
        else:
            if len(low_k) >= 4 and low_k not in stop and q_char4:
                tc4 = char_ngrams4(low_k)
                ov = len(tc4 & q_char4) / len(tc4)
                if ov >= 0.50:
                    t_qc4[k] = ov * 3.5
                    anchors.append((k, ov * 2.5))
                else:
                    t_nov[k] = idf.get(low_k, def_idf)
            elif low_k not in stop:
                t_nov[k] = idf.get(low_k, def_idf)

        pr = token_properties(toks, k, top_suf)
        if pr:
            t_lo1[k] = sum(lo_wh1.get(p, 0.0) for p in pr)
            t_lobi[k] = sum(lo_bi.get(p, 0.0) for p in pr)
            t_lohd[k] = sum(lo_hd.get(p, 0.0) for p in pr)

    ps_qex = np.concatenate([[0.0], np.cumsum(t_qex)])
    ps_qst = np.concatenate([[0.0], np.cumsum(t_qst)])
    ps_qc4 = np.concatenate([[0.0], np.cumsum(t_qc4)])
    ps_nov = np.concatenate([[0.0], np.cumsum(t_nov)])
    ps_lo1 = np.concatenate([[0.0], np.cumsum(t_lo1)])
    ps_lobi = np.concatenate([[0.0], np.cumsum(t_lobi)])
    ps_lohd = np.concatenate([[0.0], np.cumsum(t_lohd)])

    def wsum(ps, a, b_ex):
        a = max(0, a)
        b_ex = min(N, b_ex)
        return float(ps[b_ex] - ps[a]) if b_ex > a else 0.0

    cands = []
    dense_rows = []
    sparse_tok_lists = []

    for i in range(N):
        sid_i = toks[i][5]
        if sid_i not in active_sids:
            continue
        if t_isstop[i] and toks[i][1] not in {"in", "on", "at", "from", "by", "the", "a", "an", "to"}:
            continue

        _, bm_ex, bm_st, cov_ex, cov_st, c4_rec, bg_hits, rel_pos, _ = sent_meta[sid_i]
        r_i = sid_rank[sid_i]

        # Include context from neighboring tokens across the whole contiguous passage!
        l1_q = wsum(ps_qex, i - 1, i) + wsum(ps_qst, i - 1, i) + wsum(ps_qc4, i - 1, i)
        l3_q = wsum(ps_qex, i - 3, i) + wsum(ps_qst, i - 3, i) + wsum(ps_qc4, i - 3, i)
        l7_q = wsum(ps_qex, i - 7, i) + wsum(ps_qst, i - 7, i) + wsum(ps_qc4, i - 7, i)
        l14_q = wsum(ps_qex, i - 14, i) + wsum(ps_qst, i - 14, i)

        l_bg_hit = float(i >= 2 and (toks[i - 2][1], toks[i - 1][1]) in q_bigrams)
        trail_hit = float(bool(trail_prep) and i >= 1 and toks[i - 1][1] == trail_prep)
        l_ex_qw = float(i >= 1 and toks[i - 1][1] in q_all_low)
        prev_w = toks[i - 1][1] if i >= 1 else "<bos>"

        max_j = min(N, i + max_span_len)
        for j in range(i, max_j):
            # Allow span to cross at most 1 sentence boundary ONLY if no terminal period in text slice
            if toks[j][5] - sid_i > 1:
                break
            if t_isstop[j]:
                continue

            L = j - i + 1
            c_st = toks[i][3]
            c_en = toks[j][4]
            span_txt = context[c_st:c_en]
            if "\n" in span_txt:
                break

            in_qex = wsum(ps_qex, i, j + 1)
            in_qst = wsum(ps_qst, i, j + 1)
            in_qc4 = wsum(ps_qc4, i, j + 1)
            in_nov = wsum(ps_nov, i, j + 1)

            r1_q = wsum(ps_qex, j + 1, j + 2) + wsum(ps_qst, j + 1, j + 2) + wsum(ps_qc4, j + 1, j + 2)
            r3_q = wsum(ps_qex, j + 1, j + 4) + wsum(ps_qst, j + 1, j + 4) + wsum(ps_qc4, j + 1, j + 4)
            r7_q = wsum(ps_qex, j + 1, j + 8) + wsum(ps_qst, j + 1, j + 8) + wsum(ps_qc4, j + 1, j + 8)
            r14_q = wsum(ps_qex, j + 1, j + 15) + wsum(ps_qst, j + 1, j + 15)

            r_bg_hit = float(j + 2 < N and (toks[j + 1][1], toks[j + 2][1]) in q_bigrams)
            r_ex_qw = float(j + 1 < N and toks[j + 1][1] in q_all_low)
            next_w = toks[j + 1][1] if j + 1 < N else "<eos>"

            left_dist, right_dist = 25.0, 25.0
            prox_idf = 0.0
            distinct_near_q = 0
            for ap, aw in anchors:
                if ap < i:
                    d = i - ap
                    if d < left_dist:
                        left_dist = float(d)
                    prox_idf += aw / (1.0 + 0.35 * d)
                    if d <= 10:
                        distinct_near_q += 1
                elif ap > j:
                    d = ap - j
                    if d < right_dist:
                        right_dist = float(d)
                    prox_idf += aw / (1.0 + 0.35 * d)
                    if d <= 10:
                        distinct_near_q += 1

            bracketed = float(left_dist <= 6.0 and right_dist <= 6.0)
            tight_bracket = float(left_dist <= 2.0 and right_dist <= 2.0)

            sum_lo1 = wsum(ps_lo1, i, j + 1)
            sum_lobi = wsum(ps_lobi, i, j + 1)
            sum_lohd = wsum(ps_lohd, i, j + 1)
            max_lobi = float(np.max(t_lobi[i : j + 1]))
            max_lohd = float(np.max(t_lohd[i : j + 1]))
            len_prior = lp_bi.get(L, -3.8)

            broke_cap_l = float(i > 0 and toks[i - 1][5] == sid_i and t_iscap[i] and t_iscap[i - 1] and context[toks[i - 1][4] : c_st].strip() == "")
            broke_cap_r = float(j + 1 < N and toks[j + 1][5] == toks[j][5] and t_iscap[j] and t_iscap[j + 1] and context[c_en : toks[j + 1][3]].strip() == "")
            broke_num_l = float(i > 0 and t_isnum[i] and t_isnum[i - 1] and context[toks[i - 1][4] : c_st].strip() in {"", ",", "."})
            broke_num_r = float(j + 1 < N and t_isnum[j] and t_isnum[j + 1] and context[c_en : toks[j + 1][3]].strip() in {"", ",", "."})

            all_cap = float(all(t_iscap[k] for k in range(i, j + 1)) and not broke_cap_l and not broke_cap_r)
            has_num = float(any(t_isnum[k] for k in range(i, j + 1)))
            starts_art = float(toks[i][1] in {"the", "a", "an"})
            starts_other_stop = float(toks[i][1] in stop and toks[i][1] not in {"the", "a", "an"})
            internal_period = float(". " in span_txt or "; " in span_txt)
            internal_comma = float("," in span_txt)
            paren_bad = float(span_txt.count("(") != span_txt.count(")") or (span_txt.count('"') % 2 != 0))

            dense_rows.append([
                bm_ex / q_idf_total,
                bm_st / q_stem_idf_tot,
                c4_rec,
                cov_ex,
                cov_st,
                float(bg_hits),
                float(r_i == 0),
                float(r_i == 1),
                rel_pos,
                in_qex / q_idf_total,
                (in_qst + in_qc4) / q_idf_total,
                in_nov / L,
                math.log1p(in_nov),
                l1_q / q_idf_total,
                l3_q / q_idf_total,
                l7_q / q_idf_total,
                l14_q / q_idf_total,
                r1_q / q_idf_total,
                r3_q / q_idf_total,
                r7_q / q_idf_total,
                r14_q / q_idf_total,
                (l3_q + r3_q) / q_idf_total,
                (l7_q + r7_q) / q_idf_total,
                l_bg_hit,
                r_bg_hit,
                trail_hit,
                l_ex_qw,
                r_ex_qw,
                1.0 / (1.0 + 0.3 * left_dist),
                1.0 / (1.0 + 0.3 * right_dist),
                bracketed,
                tight_bracket,
                prox_idf / q_idf_total,
                float(distinct_near_q) / max(1, len(q_low_set)),
                sum_lo1 / L,
                sum_lobi / L,
                sum_lohd / L,
                max_lobi,
                max_lohd,
                t_lobi[i] + t_lohd[j],
                len_prior,
                broke_cap_l + broke_cap_r + broke_num_l + broke_num_r,
                all_cap,
                has_num - 0.15 * starts_art - 0.65 * starts_other_stop - 0.4 * internal_comma - 2.0 * internal_period - 2.5 * paren_bad,
            ])

            # Lexicalized sparse conjunction features (Rajpurkar et al.-style non-neural QA templates!)
            sh_first = t_shapes[i]
            sh_last = t_shapes[j]
            sh_pat = sh_first if L == 1 else f"{sh_first}..{sh_last}_L{min(L,6)}"
            sp_feats = [
                f"WB_SH={wh_bi}|{sh_pat}",
                f"WH_SH={wh_head}|{sh_first}",
                f"WH_SHL={wh_head}|{sh_last}",
                f"WB_LEN={wh_bi}|L={min(L,8)}",
                f"L1W={wh1}|pw={prev_w if len(prev_w)<=12 else prev_w[:12]}",
                f"R1W={wh1}|nw={next_w if len(next_w)<=12 else next_w[:12]}",
                f"LQ_MATCH={int(l_ex_qw)}|RQ_MATCH={int(r_ex_qw)}|{sh_first}",
            ]
            if len(toks[j][1]) >= 4:
                sp_feats.append(f"WH_SUF3={wh_head}|{toks[j][1][-3:]}")
            if q_head_word != "none" and toks[j][2] == q_head_word[:5]:
                sp_feats.append("SPAN_ENDS_WITH_QHEAD")
            if i >= 1 and q_head_word != "none" and toks[i - 1][2] == q_head_word[:5]:
                sp_feats.append("QHEAD_IMMEDIATELY_LEFT")
            if j + 1 < N and q_head_word != "none" and toks[j + 1][2] == q_head_word[:5]:
                sp_feats.append("QHEAD_IMMEDIATELY_RIGHT")
            if broke_cap_l or broke_cap_r:
                sp_feats.append("BROKE_PROPER_SPAN")

            sparse_tok_lists.append(sp_feats)
            cands.append((span_txt, c_st, c_en))

    # Passage answerability diagnostics (SQuAD v2)
    top_sid = ranked_sids[0][1]
    bs = sent_meta[top_sid]
    top_idxs = bs[8]
    top_low_set = {toks[k][1] for k in top_idxs}
    top_stem_set = {toks[k][2] for k in top_idxs}
    top_has_neg = any(toks[k][1] in _NEG_SET or toks[k][1].endswith("n't") for k in top_idxs)
    unm_q_idfs = [idf.get(w, def_idf) for w in q_low_set if w not in top_low_set and w[:5] not in top_stem_set]
    max_unm_idf = max(unm_q_idfs) if unm_q_idfs else 0.0
    unm_cap_frac = sum(1 for w in q_caps if w not in top_low_set) / max(1, len(q_caps)) if q_caps else 0.0
    unm_num_frac = sum(1 for w in q_nums if w not in top_low_set) / max(1, len(q_nums)) if q_nums else 0.0
    sec_bm = sent_meta[ranked_sids[1][1]][1] / q_idf_total if len(ranked_sids) > 1 else 0.0

    ans_p = np.array([
        bs[1] / q_idf_total,
        bs[2] / q_stem_idf_tot,
        bs[5],  # c4_rec
        bs[3],
        bs[4],
        max_unm_idf / 10.0,
        float(len(unm_q_idfs)) / max(1, len(q_low_set)),
        unm_cap_frac,
        unm_num_frac,
        float(bool(q_caps)),
        float(bool(q_nums)),
        float(q_has_neg != top_has_neg),
        float(bs[6]),
        (bs[1] / q_idf_total) - sec_bm,
    ], dtype=np.float64)

    if not dense_rows:
        return [("", 0, 0)], np.zeros((1, 44), dtype=np.float64), [["EMPTY"]], ans_p
    return cands, np.asarray(dense_rows, dtype=np.float64), sparse_tok_lists, ans_p


def expand_dense(F):
    n = F.shape[0]
    inter = [
        F[:, 0] * F[:, 21],
        F[:, 3] * F[:, 35],
        F[:, 21] * F[:, 35],
        F[:, 21] * F[:, 36],
        F[:, 30] * F[:, 35],
        F[:, 32] * F[:, 37],
        F[:, 32] * F[:, 38],
        F[:, 9] * F[:, 32],
        F[:, 40] * F[:, 35],
        F[:, 42] * F[:, 35],
        F[:, 13] * F[:, 17],
        np.square(F[:, 9]),
        np.square(F[:, 3]),
        np.ones(n, dtype=np.float64),
    ]
    return np.hstack([F, np.column_stack(inter)])


def _init_ctx(ctx):
    global _G_CTX
    _G_CTX = ctx


def _extract_train_spans_worker(rows):
    stats = _G_CTX["stats"]
    hasher = FeatureHasher(n_features=2**16, input_type="string", alternate_sign=False)
    d_list, s_list, y_list = [], [], []

    for r in rows:
        golds = r["answers"]["text"]
        if not golds:
            continue
        g_toks_list = [common.normalize_squad_answer(g).split() for g in golds if common.normalize_squad_answer(g)]
        if not g_toks_list:
            continue
        cands, F_raw, sp_toks, _ = generate_passage_candidates(r["context"], r["question"], stats)
        if not cands or cands[0][0] == "":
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
                        f1 += 0.18
                    if f1 > best:
                        best = f1
            y[idx] = best

        if np.max(y) <= 0.0:
            continue
        # Subsample negative spans (>30 per question) to keep training fast & well-conditioned
        pos_idx = np.where(y > 0.0)[0]
        neg_idx = np.where(y == 0.0)[0]
        if len(neg_idx) > 28:
            rng = np.random.RandomState(len(cands) + int(y.sum() * 100))
            neg_idx = rng.choice(neg_idx, size=28, replace=False)
        keep = np.sort(np.concatenate([pos_idx, neg_idx]))

        d_list.append(expand_dense(F_raw[keep]))
        s_list.append(hasher.transform([sp_toks[k] for k in keep]))
        y_list.append(y[keep])

    if not d_list:
        return None
    X_d = np.vstack(d_list)
    X_s = sparse.vstack(s_list, format="csr")
    y_all = np.concatenate(y_list)
    return (X_d, X_s, y_all)


def fit_hybrid_span_models(train_rows, stats, n_procs=16, max_q=18000):
    """
    Fits TWO complementary non-neural span scorers strictly on train.jsonl:
    1. Joint Dense + 65k Lexicalized-Sparse Closed-Form Ridge (`lsqr`)
    2. Non-Linear Impurity-Splitting ExtraTreesRegressor on the 58 dense + ridge-logit features!
    """
    ans_rows = [r for r in train_rows if r["answers"]["text"]]
    rng = np.random.RandomState(42)
    if len(ans_rows) > max_q:
        idx = rng.choice(len(ans_rows), size=max_q, replace=False)
        ans_rows = [ans_rows[i] for i in idx]

    chunks = [ans_rows[i::n_procs * 2] for i in range(n_procs * 2)]
    chunks = [c for c in chunks if c]
    with mp.Pool(processes=n_procs, initializer=_init_ctx, initargs=({"stats": stats},)) as pool:
        res = [x for x in pool.map(_extract_train_spans_worker, chunks) if x is not None]

    X_d = np.vstack([x[0] for x in res])
    X_s = sparse.vstack([x[1] for x in res], format="csr")
    y_all = np.concatenate([x[2] for x in res])

    scaler_mu = np.mean(X_d[:, :-1], axis=0)
    scaler_sd = np.maximum(np.std(X_d[:, :-1], axis=0), 1e-6)
    X_dn = np.hstack([(X_d[:, :-1] - scaler_mu) / scaler_sd, np.ones((X_d.shape[0], 1), dtype=np.float64)])

    X_joint = sparse.hstack([0.65 * sparse.csr_matrix(X_dn), 0.45 * X_s], format="csr")
    w_joint = lsqr(X_joint, y_all, damp=math.sqrt(18.0), atol=1e-6, btol=1e-6, iter_lim=250)[0]

    # Fit ExtraTrees reranker on a 180,000-span subset of dense features!
    sub_n = min(180000, X_d.shape[0])
    sub_idx = rng.choice(X_d.shape[0], size=sub_n, replace=False)
    et = ExtraTreesRegressor(n_estimators=120, max_depth=20, min_samples_leaf=6, n_jobs=n_procs, random_state=42)
    et.fit(X_d[sub_idx, :-1], y_all[sub_idx])

    return {
        "scaler_mu": scaler_mu,
        "scaler_sd": scaler_sd,
        "w_dense": w_joint[: X_dn.shape[1]],
        "w_sparse": w_joint[X_dn.shape[1] :],
        "et": et,
    }


def _predict_hybrid_worker(rows):
    stats = _G_CTX["stats"]
    w_dense = _G_CTX["w_dense"]
    w_sparse = _G_CTX["w_sparse"]
    mu = _G_CTX["scaler_mu"]
    sd = _G_CTX["scaler_sd"]
    et = _G_CTX["et"]
    alpha = _G_CTX["alpha"]
    hasher = FeatureHasher(n_features=2**16, input_type="string", alternate_sign=False)

    # Disable nested OpenMP/joblib threads inside multiprocessing worker
    et.n_jobs = 1

    out = []
    for r in rows:
        cands, F_raw, sp_toks, ans_p = generate_passage_candidates(r["context"], r["question"], stats)
        if not cands or cands[0][0] == "":
            out.append(("", -5.0, np.zeros(23, dtype=np.float64)))
            continue

        Fe = expand_dense(F_raw)
        Fe_n = np.hstack([(Fe[:, :-1] - mu) / sd, np.ones((Fe.shape[0], 1), dtype=np.float64)])
        Xs = hasher.transform(sp_toks)
        ridge_sc = 0.65 * (Fe_n @ w_dense) + 0.45 * (Xs @ w_sparse)

        # Rerank top-24 candidates with ExtraTreesRegressor!
        top_k = min(24, len(cands))
        top_idx = np.argpartition(ridge_sc, -top_k)[-top_k:]
        et_sc = et.predict(Fe[top_idx, :-1])
        comb_top = alpha * ridge_sc[top_idx] + (1.0 - alpha) * et_sc

        best_local = int(np.argmax(comb_top))
        best_i = int(top_idx[best_local])
        best_sc = float(comb_top[best_local])
        best_txt = cands[best_i][0]

        sorted_top = np.sort(comb_top)[::-1]
        top5_mean = float(np.mean(sorted_top[: min(5, len(sorted_top))]))
        margin = best_sc - (float(sorted_top[1]) if len(sorted_top) > 1 else 0.0)
        bf = F_raw[best_i]
        ans_vec = np.concatenate([
            ans_p,
            [
                best_sc,
                float(ridge_sc[best_i]),
                top5_mean,
                margin,
                bf[21],
                bf[35],
                bf[36],
                bf[9],
                1.0,
            ],
        ])
        out.append((best_txt, best_sc, ans_vec))
    return out


def predict_hybrid_parallel(rows, stats, model_pack, alpha=0.60, n_procs=16):
    ctx = dict(model_pack)
    ctx["stats"] = stats
    ctx["alpha"] = alpha
    chunks = [rows[i : i + 300] for i in range(0, len(rows), 300)]
    with mp.Pool(processes=n_procs, initializer=_init_ctx, initargs=(ctx,)) as pool:
        parts = pool.map(_predict_hybrid_worker, chunks)
    return [x for sub in parts for x in sub]


def build_ans_poly(X):
    Xc = X[:, :-1]
    n, d = Xc.shape
    cols = [Xc]
    for i in range(d):
        cols.append(Xc[:, i : i + 1] * Xc[:, i:])
    cols.append(np.ones((n, 1), dtype=np.float64))
    return np.hstack(cols)


def run_qa_dataset(dataset, is_v2=False):
    if common.result_exists(3, "extractive_qa", dataset):
        return
    t0 = time.time()
    n_procs = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)))
    dpath = os.path.join(common.BENCHMARK_ROOT, "extractive_qa", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    eval_rows = common.load_jsonl(os.path.join(dpath, "validation.jsonl"))

    # 1. Carve internal 90/10 split strictly from train.jsonl to tune Ridge/ExtraTrees blend alpha (& SQuAD v2 answerability)
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(train_rows))
    n_dev = min(6000, int(0.10 * len(train_rows)))
    dev_set = set(perm[:n_dev].tolist())
    sub_tr = [r for i, r in enumerate(train_rows) if i not in dev_set]
    sub_dv = [r for i, r in enumerate(train_rows) if i in dev_set]

    stats_sub = fit_qa_statistics(sub_tr)
    model_sub = fit_hybrid_span_models(sub_tr, stats_sub, n_procs=n_procs, max_q=16000)

    ans_dv = [r for r in sub_dv if r["answers"]["text"]][:2000]
    ans_dv_golds = [r["answers"]["text"] for r in ans_dv]
    best_alpha = 0.55
    best_f1 = -1.0
    for alpha in [0.35, 0.55, 0.75]:
        dv_out = predict_hybrid_parallel(ans_dv, stats_sub, model_sub, alpha=alpha, n_procs=n_procs)
        f1 = common.eval_squad(ans_dv_golds, [x[0] for x in dv_out], is_v2=False)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_alpha = alpha
    print(f"  [{dataset} train-dev] best ridge/ET blend alpha={best_alpha} (answerable dev F1={best_f1:.2f})")

    if is_v2:
        sample_tr = [sub_tr[i] for i in rng.choice(len(sub_tr), size=min(20000, len(sub_tr)), replace=False)]
        tr_out = predict_hybrid_parallel(sample_tr, stats_sub, model_sub, alpha=best_alpha, n_procs=n_procs)
        X_ans_tr = np.vstack([x[2] for x in tr_out])
        X_poly_tr = build_ans_poly(X_ans_tr)
        y_ans_tr = np.array([1.0 if r["answers"]["text"] else -1.0 for r in sample_tr], dtype=np.float64)

        reg_a = 40.0 * np.eye(X_poly_tr.shape[1], dtype=np.float64)
        reg_a[-1, -1] = 1e-6
        w_ans_sub = linalg.solve(X_poly_tr.T @ X_poly_tr + reg_a, X_poly_tr.T @ y_ans_tr, assume_a="pos")

        et_ans_sub = ExtraTreesClassifier(n_estimators=250, max_depth=20, min_samples_leaf=4, n_jobs=n_procs, random_state=42)
        et_ans_sub.fit(X_ans_tr[:, :-1], (y_ans_tr > 0).astype(np.int64))

        dv_full = predict_hybrid_parallel(sub_dv, stats_sub, model_sub, alpha=best_alpha, n_procs=n_procs)
        X_ans_dv = np.vstack([x[2] for x in dv_full])
        p_ridge_dv = np.clip(0.5 * (build_ans_poly(X_ans_dv) @ w_ans_sub + 1.0), 0.01, 0.99)
        p_et_dv = et_ans_sub.predict_proba(X_ans_dv[:, :-1])[:, 1]
        p_ans_dv = 0.45 * p_ridge_dv + 0.55 * p_et_dv
        f1_hat_dv = np.clip(np.array([x[1] for x in dv_full], dtype=np.float64), 0.05, 1.0)
        # Bayes-optimal expected SQuAD v2 F1 gain: p_ans * f1_hat - (1 - p_ans)
        eu_dv = p_ans_dv * f1_hat_dv - (1.0 - p_ans_dv)
        dv_golds = [r["answers"]["text"] for r in sub_dv]

        # Reweight train-dev evaluation to class-balanced (50/50 ans vs unans) if train is imbalanced
        is_ans_dv = np.array([bool(g) for g in dv_golds], dtype=bool)
        w_pos = 0.5 / max(1e-6, float(np.mean(is_ans_dv)))
        w_neg = 0.5 / max(1e-6, float(np.mean(~is_ans_dv)))
        ex_f1_span = np.array([
            common.eval_squad([dv_golds[i]], [dv_full[i][0]], is_v2=True)["f1"] for i in range(len(sub_dv))
        ], dtype=np.float64)
        ex_f1_null = np.where(is_ans_dv, 0.0, 100.0)
        sample_w = np.where(is_ans_dv, w_pos, w_neg)

        best_th = 0.0
        best_v2_f1 = -1.0
        for th in np.linspace(-0.65, 0.45, 111):
            pick_span = eu_dv >= th
            f1 = float(np.sum(sample_w * np.where(pick_span, ex_f1_span, ex_f1_null)) / np.sum(sample_w))
            if f1 > best_v2_f1:
                best_v2_f1 = f1
                best_th = float(th)
        print(f"  [squad_v2 train-dev] calibrated Bayes expected-F1 threshold={best_th:.4f} (balanced dev F1={best_v2_f1:.2f})")

    # 2. Refit on 100% of train.jsonl and evaluate ONCE on official validation.jsonl
    stats_full = fit_qa_statistics(train_rows)
    model_full = fit_hybrid_span_models(train_rows, stats_full, n_procs=n_procs, max_q=22000)

    if is_v2:
        sample_full = [train_rows[i] for i in rng.choice(len(train_rows), size=min(26000, len(train_rows)), replace=False)]
        tr_full_out = predict_hybrid_parallel(sample_full, stats_full, model_full, alpha=best_alpha, n_procs=n_procs)
        X_ans_full = np.vstack([x[2] for x in tr_full_out])
        X_poly_full = build_ans_poly(X_ans_full)
        y_ans_full = np.array([1.0 if r["answers"]["text"] else -1.0 for r in sample_full], dtype=np.float64)

        reg_a = 40.0 * np.eye(X_poly_full.shape[1], dtype=np.float64)
        reg_a[-1, -1] = 1e-6
        w_ans_full = linalg.solve(X_poly_full.T @ X_poly_full + reg_a, X_poly_full.T @ y_ans_full, assume_a="pos")
        et_ans_full = ExtraTreesClassifier(n_estimators=300, max_depth=22, min_samples_leaf=4, n_jobs=n_procs, random_state=42)
        et_ans_full.fit(X_ans_full[:, :-1], (y_ans_full > 0).astype(np.int64))

        ev_out = predict_hybrid_parallel(eval_rows, stats_full, model_full, alpha=best_alpha, n_procs=n_procs)
        X_ans_ev = np.vstack([x[2] for x in ev_out])
        p_ridge_ev = np.clip(0.5 * (build_ans_poly(X_ans_ev) @ w_ans_full + 1.0), 0.01, 0.99)
        p_et_ev = et_ans_full.predict_proba(X_ans_ev[:, :-1])[:, 1]
        p_ans_ev = 0.45 * p_ridge_ev + 0.55 * p_et_ev
        f1_hat_ev = np.clip(np.array([x[1] for x in ev_out], dtype=np.float64), 0.05, 1.0)
        eu_ev = p_ans_ev * f1_hat_ev - (1.0 - p_ans_ev)
        preds = [ev_out[i][0] if eu_ev[i] >= best_th else "" for i in range(len(eval_rows))]
    else:
        ev_out = predict_hybrid_parallel(eval_rows, stats_full, model_full, alpha=best_alpha, n_procs=n_procs)
        preds = [x[0] for x in ev_out]

    golds = [r["answers"]["text"] for r in eval_rows]
    metrics = common.eval_squad(golds, preds, is_v2=is_v2)
    method_desc = (
        "Abbreviation-Aware Contiguous Passage Stream + Fuzzy Char4/Stem BM25 + 65k Lexicalized-Conjunction Closed-Form Ridge + Top-24 ExtraTrees Span Reranker"
        + (" + Ridge/ExtraTrees Answerability Ensemble" if is_v2 else "")
    )
    common.save_result(
        iteration=3,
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
