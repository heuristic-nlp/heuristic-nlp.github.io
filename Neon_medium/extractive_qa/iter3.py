#!/usr/bin/env python3
"""Iter 3 (Extractive QA): BM25+Bigram Retrieval + Rich Span Gen + Sparse Lexicalized x Dense QType Features + Internal-Dev Calibrated Ridge."""
import collections, math, re, sys, time
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_squad, compute_f1_qa, save_hl_result

STOP = {"the","a","an","is","are","was","were","in","on","at","to","of","for","and","or","by","with","as","from","that","this","it","be","has","have","had","do","does","did","what","which","who","whom","where","when","why","how","many","much","into","about","than","then","also","its","their","his","her","they","them","been","being"}
TOK_RE = re.compile(r"[A-Za-z0-9]+(?:['\.-][A-Za-z0-9]+)*")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
YEAR_RE = re.compile(r"^(?:1[0-9]{3}|20[0-2][0-9])s?$")
MONTHS = {"january","february","march","april","may","june","july","august","september","october","november","december"}
NUM_WORDS = {"one","two","three","four","five","six","seven","eight","nine","ten","hundred","thousand","million","billion","first","second","third"}

def shape_str(w):
    if YEAR_RE.match(w): return "YEAR"
    if w.isdigit(): return "DIG"
    if any(c.isdigit() for c in w): return "ALNUM"
    if w.isupper() and len(w) > 1: return "ALLCAPS"
    if w[0].isupper(): return "INITCAP"
    return "low"

def detect_qtype(q):
    ql = q.lower().strip()
    qt = np.zeros(12, dtype=np.float32)
    wh = "other"
    if re.search(r"\bwho\b|\bwhom\b|\bwhose\b", ql): qt[0] = 1.0; wh = "who"
    if re.search(r"\bwhen\b|\bwhat year\b|\bwhich year\b|\bwhat date\b|\bwhat century\b", ql): qt[1] = 1.0; wh = "when"
    if re.search(r"\bwhere\b|\bwhat city\b|\bwhat country\b|\bwhich country\b|\bwhat state\b|\bwhat location\b", ql): qt[2] = 1.0; wh = "where"
    if re.search(r"\bhow many\b|\bhow much\b|\bhow old\b|\bhow long\b|\bhow far\b|\bwhat percentage\b|\bhow often\b", ql): qt[3] = 1.0; wh = "how_num"
    if re.search(r"\bwhat year\b|\bwhich year\b|\bin what year\b", ql): qt[4] = 1.0; wh = "year"
    if re.search(r"\bwhy\b", ql): qt[5] = 1.0; wh = "why"
    if re.search(r"\bwhat\b|\bwhich\b", ql): qt[6] = 1.0
    if re.search(r"\bhow\b", ql): qt[7] = 1.0
    if re.search(r"\bname\b|\bcalled\b|\bknown as\b", ql): qt[8] = 1.0
    if re.search(r"\bpercent\b|%|\bpopulation\b|\bnumber\b|\bamount\b|\bcost\b|\bprice\b", ql): qt[9] = 1.0
    if re.search(r"\bwhat type\b|\bwhat kind\b|\bwhat language\b|\bwhat religion\b", ql): qt[10] = 1.0
    if re.search(r"\bfirst\b|\blast\b|\blargest\b|\bsmallest\b|\bhighest\b|\bmost\b", ql): qt[11] = 1.0
    q_words = TOK_RE.findall(ql)
    q_head = "_".join(q_words[:2]) if len(q_words) >= 2 else (q_words[0] if q_words else "none")
    return qt, wh, q_head

def span_type_vec(span_toks, raw_text, prev_w, next_w):
    st = np.zeros(12, dtype=np.float32)
    lows = [t.lower() for t in span_toks]
    st[0] = float(all(t[0].isupper() for t in span_toks if t.lower() not in STOP) and any(t[0].isupper() for t in span_toks))
    st[1] = float(any(YEAR_RE.match(t) for t in span_toks))
    st[2] = float(any(l in MONTHS for l in lows))
    st[3] = float(any(any(c.isdigit() for c in t) or l in NUM_WORDS for t, l in zip(span_toks, lows)))
    st[4] = float("%" in raw_text or "percent" in lows)
    st[5] = float("$" in raw_text or "million" in lows or "billion" in lows)
    st[6] = float(prev_w in ("in", "at", "on", "near", "from", "to", "into"))
    st[7] = float(prev_w in ("by", "with", "as", "named", "called", "be", "was", "is", "were"))
    st[8] = float(prev_w in ("of", "the", "a", "an"))
    st[9] = float(len(span_toks) == 1)
    st[10] = float(2 <= len(span_toks) <= 3)
    st[11] = float(next_w in ("is", "was", "were", "are", "and", "or", ",", "."))
    return st

def generate_candidates(context, question, idf, max_cands=55):
    q_toks = [t.lower() for t in TOK_RE.findall(question)]
    q_content = [t for t in q_toks if t not in STOP]
    q_set = set(q_content) if q_content else set(q_toks)
    q_bg = set(zip(q_toks, q_toks[1:]))
    q_tg = set(zip(q_toks, q_toks[1:], q_toks[2:]))
    q_idf_sum = sum(idf.get(w, 2.0) for w in q_set) + 1e-6
    qt, wh, q_head = detect_qtype(question)

    sents = SENT_RE.split(context.strip())
    sent_scored = []
    avg_sl = max(sum(len(s.split()) for s in sents) / max(len(sents), 1), 10.0)
    for s_idx, s in enumerate(sents):
        stoks = [t.lower() for t in TOK_RE.findall(s)]
        tf = collections.Counter(stoks)
        sl = max(len(stoks), 1)
        # BM25-style sentence score
        bm25 = 0.0
        for w in q_set:
            f = tf.get(w, 0)
            if f > 0:
                bm25 += idf.get(w, 2.0) * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * sl / avg_sl))
        bm25 /= q_idf_sum
        uni_ov = sum(idf.get(w, 2.0) for w in (q_set & set(stoks))) / q_idf_sum
        bg_ov = len(q_bg & set(zip(stoks, stoks[1:]))) / max(len(q_bg), 1)
        tg_ov = len(q_tg & set(zip(stoks, stoks[1:], stoks[2:]))) / max(len(q_tg), 1)
        comb = bm25 + 0.5 * bg_ov + 0.5 * tg_ov
        sent_scored.append((comb, bm25, uni_ov, bg_ov, tg_ov, s_idx, s))
    sent_scored.sort(key=lambda x: x[0], reverse=True)
    top_sents = sent_scored[:3]
    max_sent_sc = top_sents[0][0] if top_sents else 0.0
    second_sent_sc = top_sents[1][0] if len(top_sents) > 1 else 0.0

    cands = []
    seen_spans = set()
    for s_rank, (s_sc, bm25, uni_ov, bg_ov, tg_ov, s_idx, s) in enumerate(top_sents):
        raw = [(m.group(0), m.start(), m.end()) for m in TOK_RE.finditer(s)]
        L = len(raw)
        if L == 0:
            continue
        lows = [x[0].lower() for x in raw]
        q_pos = [k for k, w in enumerate(lows) if w in q_set]

        cand_ij = []
        # 1) Entity / Proper NP / Numeric / Date runs
        i = 0
        while i < L:
            if raw[i][0][0].isupper() or any(c.isdigit() for c in raw[i][0]) or lows[i] in MONTHS:
                j = i
                while j + 1 < L and j - i < 6 and (raw[j+1][0][0].isupper() or any(c.isdigit() for c in raw[j+1][0]) or lows[j+1] in ("of","the","and","in","-","to") or lows[j+1] in MONTHS):
                    j += 1
                while j > i and lows[j] in ("of","the","and","in","-","to"):
                    j -= 1
                cand_ij.append((i, j))
                if j > i:
                    cand_ij.append((i, i))
                    cand_ij.append((j, j))
                i = j + 1
            else:
                i += 1
        # 2) Quoted spans
        for m in re.finditer(r'"([^"]{1,60})"', s):
            a_pos, b_pos = m.start(1), m.end(1)
            tok_is = [k for k, (_, ts, te) in enumerate(raw) if ts >= a_pos and te <= b_pos]
            if tok_is:
                cand_ij.append((tok_is[0], tok_is[-1]))
        # 3) 1-4 word non-stopword windows near question anchors
        for i in range(L):
            if lows[i] in STOP or lows[i] in q_set:
                continue
            min_d = min((abs(i - qp) for qp in q_pos), default=20)
            if min_d <= 8:
                for span_l in (1, 2, 3, 4):
                    j = i + span_l - 1
                    if j < L and lows[j] not in STOP:
                        cand_ij.append((i, j))

        for i, j in cand_ij:
            text = s[raw[i][1]:raw[j][2]]
            if text in seen_spans or len(text) > 90:
                continue
            seen_spans.add(text)
            sp_toks = [raw[k][0] for k in range(i, j + 1)]
            sp_lows = lows[i:j + 1]
            prev_w = lows[i - 1] if i > 0 else "<BOS>"
            prev2_w = lows[i - 2] if i > 1 else "<BOS>"
            next_w = lows[j + 1] if j + 1 < L else "<EOS>"

            d_left = min((i - qp for qp in q_pos if qp < i), default=25)
            d_right = min((qp - j for qp in q_pos if qp > j), default=25)
            d_min = min(d_left, d_right)

            win_l3 = lows[max(0, i - 3):i]
            win_r3 = lows[j + 1:min(L, j + 4)]
            win_l6 = lows[max(0, i - 6):i]
            win_r6 = lows[j + 1:min(L, j + 7)]
            w_l3 = sum(idf.get(w, 2.0) for w in set(win_l3) & q_set) / q_idf_sum
            w_r3 = sum(idf.get(w, 2.0) for w in set(win_r3) & q_set) / q_idf_sum
            w_l6 = sum(idf.get(w, 2.0) for w in set(win_l6) & q_set) / q_idf_sum
            w_r6 = sum(idf.get(w, 2.0) for w in set(win_r6) & q_set) / q_idf_sum

            ov_in_span = sum(1 for w in sp_lows if w in q_set) / len(sp_lows)
            exact_in_q = float(text.lower() in question.lower())
            span_idf = sum(idf.get(w, 2.0) for w in sp_lows if w not in STOP) / max(len(sp_lows), 1)
            # Check if span occurs multiple times in context
            ctx_freq = min(context.count(text), 5) / 5.0

            st = span_type_vec(sp_toks, text, prev_w, next_w)
            cross = np.outer(qt, st).ravel() # 144 features
            base = np.array([
                s_sc, bm25, uni_ov, bg_ov, tg_ov, s_sc - second_sent_sc,
                float(s_rank == 0), float(s_rank == 1), float(s_idx == 0),
                1.0 / (1.0 + d_min), 1.0 / (1.0 + d_left), 1.0 / (1.0 + d_right),
                w_l3, w_r3, w_l6, w_r6, w_l3 + w_r3, w_l6 + w_r6,
                ov_in_span, exact_in_q, span_idf / 10.0, len(sp_toks) / 5.0,
                ctx_freq, float(i == 0), float(j == L - 1),
            ], dtype=np.float32)
            dense = np.concatenate([base, qt, st, cross])
            sh_sig = "_".join(shape_str(t) for t in sp_toks[:3])
            sparse_toks = [
                f"wh={wh}|prev={prev_w}", f"wh={wh}|next={next_w}",
                f"wh={wh}|p2={prev2_w}_{prev_w}", f"wh={wh}|sh={sh_sig}",
                f"qh={q_head}|sh={sh_sig}", f"qh={q_head}|prev={prev_w}",
                f"prev={prev_w}|sh={sh_sig}", f"sh={sh_sig}|len={len(sp_toks)}",
            ]
            cands.append((text, dense, sparse_toks, s_sc))
            if len(cands) >= max_cands:
                break
        if len(cands) >= max_cands:
            break
    return cands, max_sent_sc, second_sent_sc

def build_matrix(dense_list, sparse_list, hasher):
    Xd = csr_matrix(np.vstack(dense_list))
    Xs = hasher.transform(sparse_list)
    return hstack([Xd, Xs * 0.5]).tocsr()

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("extractive_qa", name)

    # Strictly train-only IDF
    df = collections.Counter()
    seen_ctx = set()
    for r in train_rows:
        c = r["context"]
        if c not in seen_ctx:
            seen_ctx.add(c)
            for w in set(t.lower() for t in TOK_RE.findall(c)):
                df[w] += 1
    N = max(len(seen_ctx), 1)
    idf = {w: math.log((N + 1) / (c + 1)) + 1.0 for w, c in df.items()}

    is_v2 = (name == "squad_v2")
    # Strict internal dev split carved from train_rows for threshold/alpha calibration!
    tr_pool = train_rows[:25000]
    split_at = int(len(tr_pool) * 0.90)
    tr_sub = tr_pool[:split_at]
    dev_sub = tr_pool[split_at:]

    hasher = FeatureHasher(n_features=2**15, input_type="string", alternate_sign=False)

    d_list, s_list, y_list = [], [], []
    ans_X, ans_y = [], []
    for r in tr_sub:
        golds = r["answers"]["text"]
        cands, max_sc, sec_sc = generate_candidates(r["context"], r["question"], idf, max_cands=35)
        if not cands:
            continue
        if golds:
            for text, dense, sp_toks, _ in cands:
                f1 = max(compute_f1_qa(g, text) for g in golds)
                d_list.append(dense)
                s_list.append(sp_toks)
                y_list.append(f1)
            if is_v2:
                ans_X.append(np.concatenate([cands[0][1][:25], [max_sc, sec_sc, len(cands) / 35.0]]))
                ans_y.append(1.0)
        elif is_v2:
            ans_X.append(np.concatenate([cands[0][1][:25], [max_sc, sec_sc, len(cands) / 35.0]]))
            ans_y.append(0.0)

    X_tr = build_matrix(d_list, s_list, hasher)
    y_tr = np.array(y_list, dtype=np.float32)

    clf = Ridge(alpha=20.0, solver="lsqr", tol=1e-3)
    clf.fit(X_tr, y_tr)

    # Calibrate squad_v2 unanswerable threshold STRICTLY on internal dev_sub (zero test leakage!)
    best_thresh = 0.0
    if is_v2:
        # Score dev_sub candidates and pick threshold maximizing F1 on dev_sub
        dev_scores = []
        for r in dev_sub:
            cands, max_sc, _ = generate_candidates(r["context"], r["question"], idf, max_cands=45)
            if not cands:
                dev_scores.append((r, "", -1.0, 0.0))
                continue
            Xm = build_matrix([c[1] for c in cands], [c[2] for c in cands], hasher)
            sc = clf.predict(Xm)
            bi = int(sc.argmax())
            dev_scores.append((r, cands[bi][0], float(sc[bi]), max_sc))

        best_dev_f1 = -1.0
        for th in np.linspace(0.15, 0.65, 21):
            p_dev = {r["id"]: (txt if sc >= th else "") for r, txt, sc, _ in dev_scores}
            m_dev = evaluate_squad(dev_sub, p_dev)
            if m_dev["f1"] > best_dev_f1:
                best_dev_f1 = m_dev["f1"]
                best_thresh = float(th)

    # Evaluate on held-out eval_rows
    preds = {}
    for r in eval_rows:
        cands, max_sc, _ = generate_candidates(r["context"], r["question"], idf, max_cands=55)
        if not cands:
            preds[r["id"]] = ""
            continue
        Xm = build_matrix([c[1] for c in cands], [c[2] for c in cands], hasher)
        sc = clf.predict(Xm)
        bi = int(sc.argmax())
        txt = cands[bi][0]
        if is_v2 and float(sc[bi]) < best_thresh:
            txt = ""
        preds[r["id"]] = txt

    metrics = evaluate_squad(eval_rows, preds)
    notes = f"internal_dev_thresh={best_thresh:.3f}" if is_v2 else ""
    save_hl_result(3, "extractive_qa", name, "BM25+Bigram + Rich Span Gen + SparseLex+DenseQType Ridge + Dev-Calibrated Null", eval_split, len(train_rows), len(eval_rows), metrics, time.time() - t0, notes=notes)

if __name__ == "__main__":
    for ds in ["adversarial_qa", "squad_v1", "squad_v2"]:
        run_dataset(ds)
