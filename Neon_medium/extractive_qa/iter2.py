#!/usr/bin/env python3
"""Iter 2 (Extractive QA): Candidate Span Generator + Question-Type x Span-Type Features + Closed-form Ridge Span Reranker."""
import collections, math, re, sys, time
import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_squad, compute_f1_qa, save_hl_result

STOP = {"the","a","an","is","are","was","were","in","on","at","to","of","for","and","or","by","with","as","from","that","this","it","be","has","have","had","do","does","did","what","which","who","whom","where","when","why","how","many","much","into","about","than","then","also","its","their","his","her","they","them","were","been","being"}
TOK_RE = re.compile(r"[A-Za-z0-9]+(?:['\.-][A-Za-z0-9]+)*")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
YEAR_RE = re.compile(r"^(?:1[0-9]{3}|20[0-2][0-9])s?$")
MONTHS = {"january","february","march","april","may","june","july","august","september","october","november","december"}
NUM_WORDS = {"one","two","three","four","five","six","seven","eight","nine","ten","hundred","thousand","million","billion","first","second","third"}

def detect_qtype(q):
    ql = q.lower().strip()
    qt = np.zeros(10, dtype=np.float32)
    if re.search(r"\bwho\b|\bwhom\b|\bwhose\b", ql): qt[0] = 1.0
    if re.search(r"\bwhen\b|\bwhat year\b|\bwhich year\b|\bwhat date\b|\bwhat century\b", ql): qt[1] = 1.0
    if re.search(r"\bwhere\b|\bwhat city\b|\bwhat country\b|\bwhich country\b|\bwhat state\b|\bwhat location\b", ql): qt[2] = 1.0
    if re.search(r"\bhow many\b|\bhow much\b|\bhow old\b|\bhow long\b|\bhow far\b|\bwhat percentage\b|\bhow often\b", ql): qt[3] = 1.0
    if re.search(r"\bwhat year\b|\bwhich year\b|\bin what year\b", ql): qt[4] = 1.0
    if re.search(r"\bwhy\b", ql): qt[5] = 1.0
    if re.search(r"\bwhat\b|\bwhich\b", ql): qt[6] = 1.0
    if re.search(r"\bhow\b", ql): qt[7] = 1.0
    if re.search(r"\bname\b|\bcalled\b|\bknown as\b", ql): qt[8] = 1.0
    if re.search(r"\bpercent\b|%|\bpopulation\b|\bnumber\b|\bamount\b|\bcost\b|\bprice\b", ql): qt[9] = 1.0
    return qt

def span_type_vec(span_toks, raw_text, prev_w, next_w):
    st = np.zeros(10, dtype=np.float32)
    lows = [t.lower() for t in span_toks]
    st[0] = float(all(t[0].isupper() for t in span_toks if t.lower() not in STOP) and any(t[0].isupper() for t in span_toks)) # Proper NP
    st[1] = float(any(YEAR_RE.match(t) for t in span_toks)) # Year
    st[2] = float(any(l in MONTHS for l in lows)) # Date/Month
    st[3] = float(any(any(c.isdigit() for c in t) or l in NUM_WORDS for t, l in zip(span_toks, lows))) # Numeric
    st[4] = float("%" in raw_text or "percent" in lows) # Percent
    st[5] = float("$" in raw_text or "million" in lows or "billion" in lows) # Money/Large num
    st[6] = float(prev_w in ("in", "at", "on", "near", "from", "to")) # Loc/Time prep
    st[7] = float(prev_w in ("by", "with", "as", "named", "called")) # Agent/Name prep
    st[8] = float(prev_w in ("of", "the", "a", "an")) # NP intro
    st[9] = float(len(span_toks) == 1)
    return st

def generate_candidates(context, question, idf, max_cands=45):
    q_toks = [t.lower() for t in TOK_RE.findall(question)]
    q_content = [t for t in q_toks if t not in STOP]
    q_set = set(q_content) if q_content else set(q_toks)
    q_bg = set(zip(q_toks, q_toks[1:]))
    q_idf_sum = sum(idf.get(w, 2.0) for w in q_set) + 1e-6
    qt = detect_qtype(question)

    sents = SENT_RE.split(context.strip())
    sent_scored = []
    for s_idx, s in enumerate(sents):
        stoks = [t.lower() for t in TOK_RE.findall(s)]
        sset = set(stoks)
        sbg = set(zip(stoks, stoks[1:]))
        uni_ov = sum(idf.get(w, 2.0) for w in (q_set & sset)) / q_idf_sum
        bg_ov = len(q_bg & sbg) / max(len(q_bg), 1)
        sent_scored.append((uni_ov + 0.35 * bg_ov, uni_ov, bg_ov, s_idx, s))
    sent_scored.sort(key=lambda x: x[0], reverse=True)
    top_sents = sent_scored[:2]
    max_sent_sc = top_sents[0][0] if top_sents else 0.0

    cands = []
    seen_spans = set()
    for s_rank, (s_sc, uni_ov, bg_ov, s_idx, s) in enumerate(top_sents):
        raw = [(m.group(0), m.start(), m.end()) for m in TOK_RE.finditer(s)]
        L = len(raw)
        lows = [x[0].lower() for x in raw]
        q_pos = [k for k, w in enumerate(lows) if w in q_set]

        # Candidate spans: all capitalized runs, numeric runs, and 1-4 word windows near q_pos
        cand_ij = []
        # 1) Capitalized / numeric entity runs
        i = 0
        while i < L:
            if raw[i][0][0].isupper() or any(c.isdigit() for c in raw[i][0]) or lows[i] in MONTHS:
                j = i
                while j + 1 < L and j - i < 5 and (raw[j+1][0][0].isupper() or any(c.isdigit() for c in raw[j+1][0]) or lows[j+1] in ("of","the","and","in","-") or lows[j+1] in MONTHS):
                    j += 1
                while j > i and lows[j] in ("of","the","and","in","-"):
                    j -= 1
                cand_ij.append((i, j))
                if j > i:
                    cand_ij.append((i, i))
                i = j + 1
            else:
                i += 1
        # 2) 1-3 word non-stopword spans near question anchor words
        for i in range(L):
            if lows[i] in STOP or lows[i] in q_set:
                continue
            min_d = min((abs(i - qp) for qp in q_pos), default=20)
            if min_d <= 8:
                for span_l in (1, 2, 3):
                    j = i + span_l - 1
                    if j < L and lows[j] not in STOP:
                        cand_ij.append((i, j))

        for i, j in cand_ij:
            text = s[raw[i][1]:raw[j][2]]
            if text in seen_spans or len(text) > 80:
                continue
            seen_spans.add(text)
            sp_toks = [raw[k][0] for k in range(i, j + 1)]
            sp_lows = lows[i:j + 1]
            prev_w = lows[i - 1] if i > 0 else "<BOS>"
            next_w = lows[j + 1] if j + 1 < L else "<EOS>"

            # Distances to question words
            d_left = min((i - qp for qp in q_pos if qp < i), default=25)
            d_right = min((qp - j for qp in q_pos if qp > j), default=25)
            d_min = min(d_left, d_right)

            # Local window IDF overlap with question
            win_l = lows[max(0, i - 5):i]
            win_r = lows[j + 1:min(L, j + 6)]
            win_idf_l = sum(idf.get(w, 2.0) for w in set(win_l) & q_set) / q_idf_sum
            win_idf_r = sum(idf.get(w, 2.0) for w in set(win_r) & q_set) / q_idf_sum
            ov_in_span = sum(1 for w in sp_lows if w in q_set) / len(sp_lows)
            span_idf = sum(idf.get(w, 2.0) for w in sp_lows if w not in STOP) / max(len(sp_lows), 1)

            st = span_type_vec(sp_toks, text, prev_w, next_w)
            # Cross-product qt (10) x st (10) = 100 interaction features!
            cross = np.outer(qt, st).ravel()
            base = np.array([
                s_sc, uni_ov, bg_ov, float(s_rank == 0), float(s_idx == 0),
                1.0 / (1.0 + d_min), 1.0 / (1.0 + d_left), 1.0 / (1.0 + d_right),
                win_idf_l, win_idf_r, win_idf_l + win_idf_r,
                ov_in_span, span_idf / 10.0, len(sp_toks) / 5.0,
                float(i == 0), float(j == L - 1),
            ], dtype=np.float32)
            feat = np.concatenate([base, qt, st, cross])
            cands.append((text, feat, s_sc))
            if len(cands) >= max_cands:
                break
        if len(cands) >= max_cands:
            break
    return cands, max_sent_sc

def run_dataset(name):
    t0 = time.time()
    train_rows, eval_rows, eval_split, _ = load_task_splits("extractive_qa", name)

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

    # Subsample up to 15k train Qs for fast closed-form Ridge fitting
    is_v2 = (name == "squad_v2")
    tr_subset = train_rows[:15000]
    X_list, y_list = [], []
    ans_X, ans_y = [], []
    for r in tr_subset:
        golds = r["answers"]["text"]
        cands, max_sc = generate_candidates(r["context"], r["question"], idf, max_cands=35)
        if not cands:
            continue
        if golds:
            for text, feat, _ in cands:
                f1 = max(compute_f1_qa(g, text) for g in golds)
                X_list.append(feat)
                y_list.append(f1)
            if is_v2:
                ans_X.append(np.concatenate([cands[0][1][:16], [max_sc, len(cands) / 35.0]]))
                ans_y.append(1.0)
        elif is_v2:
            ans_X.append(np.concatenate([cands[0][1][:16], [max_sc, len(cands) / 35.0]]))
            ans_y.append(0.0)

    X_tr = np.vstack(X_list)
    y_tr = np.array(y_list, dtype=np.float32)
    clf = Ridge(alpha=10.0, solver="cholesky")
    clf.fit(X_tr, y_tr)

    ans_clf = None
    if is_v2 and ans_X:
        ans_clf = Ridge(alpha=10.0, solver="cholesky")
        ans_clf.fit(np.vstack(ans_X), np.array(ans_y, dtype=np.float32))

    preds = {}
    for r in eval_rows:
        cands, max_sc = generate_candidates(r["context"], r["question"], idf, max_cands=45)
        if not cands:
            preds[r["id"]] = ""
            continue
        feats = np.vstack([c[1] for c in cands])
        scores = clf.predict(feats)
        best_i = int(scores.argmax())
        best_text = cands[best_i][0]
        if is_v2 and ans_clf is not None:
            af = np.concatenate([cands[best_i][1][:16], [max_sc, len(cands) / 35.0]])[None, :]
            p_ans = float(ans_clf.predict(af)[0])
            if p_ans < 0.50 or scores[best_i] < 0.12:
                best_text = ""
        preds[r["id"]] = best_text

    metrics = evaluate_squad(eval_rows, preds)
    save_hl_result(2, "extractive_qa", name, "Candidate Span Gen + QType x SpanType (136f) + Cholesky Ridge Reranker", eval_split, len(train_rows), len(eval_rows), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["adversarial_qa", "squad_v1", "squad_v2"]:
        run_dataset(ds)
