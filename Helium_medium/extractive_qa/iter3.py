import math
import re
import string
import sys
import time
from collections import Counter
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_jsonl, save_result

ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)
STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "it", "this", "that", "and", "or", "but", "which", "who", "whom", "what", "where", "when", "why", "how", "did", "do", "does", "has", "have", "had"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
MONEY_RE = re.compile(r"[\$€£]|\b(dollar|dollars|million|billion|percent|%)\b", re.IGNORECASE)
QUOTE_RE = re.compile(r'"([^"]{1,60})"')


def normalize_answer(s):
    s = s.lower()
    s = s.translate(PUNCT_TABLE)
    s = ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def compute_exact(a_gold, a_pred):
    return float(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold, a_pred):
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return float(gold_toks == pred_toks)
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pred_toks)
    r = num_same / len(gold_toks)
    return (2 * p * r) / (p + r)


def eval_qa(rows, preds):
    em_sum = 0.0
    f1_sum = 0.0
    for r, pred in zip(rows, preds):
        golds = r["answers"]["text"] or [""]
        em_sum += max(compute_exact(g, pred) for g in golds)
        f1_sum += max(compute_f1(g, pred) for g in golds)
    n = max(len(rows), 1)
    return 100.0 * f1_sum / n, 100.0 * em_sum / n


def tok_words(s):
    return [w.lower() for w in WORD_RE.findall(s)]


def fit_idf(rows):
    df = Counter()
    for r in rows:
        for w in set(tok_words(r["context"])):
            df[w] += 1
    N = len(rows)
    return {w: math.log((N + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}


def bm25_rank_sentences(sents, q_toks, idf, avg_len=22.0, k1=1.2, b=0.75):
    scored = []
    q_cnt = Counter(q_toks)
    q_bg = {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)}
    q_tg = {(q_toks[i], q_toks[i + 1], q_toks[i + 2]) for i in range(len(q_toks) - 2)}
    for si, s in enumerate(sents):
        sw = tok_words(s)
        sc = Counter(sw)
        dl = len(sw)
        score = 0.0
        for w in q_cnt:
            tf = sc.get(w, 0)
            if tf == 0:
                continue
            w_idf = idf.get(w, 1.0)
            score += w_idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(avg_len, 1.0)))
        s_bg = {(sw[i], sw[i + 1]) for i in range(len(sw) - 1)}
        s_tg = {(sw[i], sw[i + 1], sw[i + 2]) for i in range(len(sw) - 2)}
        score += 1.8 * len(q_bg & s_bg) + 3.0 * len(q_tg & s_tg)
        scored.append((score, si, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def generate_candidates(context, question, idf, top_k_sents=3, max_cands=28):
    sents = [s.strip() for s in SENT_SPLIT_RE.split(context) if s.strip()]
    if not sents:
        return [("", np.zeros(32, dtype=np.float32))], 0.0, 0.0, 0.0, 0.0
    q_toks = tok_words(question)
    q_set = set(q_toks)
    q_content = {w for w in q_set if w not in STOP}
    ql = question.lower().strip()

    q_who = int(ql.startswith("who") or "who " in ql[:15] or "whom" in ql[:20])
    q_when = int(ql.startswith("when") or "what year" in ql or "what date" in ql or "how long" in ql or "which year" in ql)
    q_where = int(ql.startswith("where") or "what place" in ql or "what country" in ql or "what city" in ql or "which country" in ql)
    q_howmany = int("how many" in ql or "how much" in ql or "how old" in ql or "how big" in ql or "what percentage" in ql)
    q_why = int(ql.startswith("why") or "what reason" in ql or "what cause" in ql)
    q_what = int(ql.startswith("what") or ql.startswith("which"))
    q_idf_sum = sum(idf.get(w, 1.0) for w in q_content) + 1e-6

    ranked = bm25_rank_sentences(sents, q_toks, idf)
    max_bm25 = ranked[0][0]
    ctx_toks = set(tok_words(context))
    q_cov_ctx = sum(idf.get(w, 1.0) for w in (q_content & ctx_toks)) / q_idf_sum
    q_digits = {w for w in q_set if any(c.isdigit() for c in w)}
    ctx_digits = {w for w in ctx_toks if any(c.isdigit() for c in w)}
    dig_mismatch = float(bool(q_digits) and not (q_digits & ctx_digits))

    q_bg = {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)}
    q_cap_miss = 0.0
    q_caps = {w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", question[1:])}
    if q_caps:
        q_cap_miss = float(len(q_caps - ctx_toks)) / len(q_caps)

    cands = []
    seen = set()
    for rank_i, (s_score, si, s) in enumerate(ranked[:top_k_sents]):
        matches = list(re.finditer(r"\S+", s))
        if not matches:
            continue
        raw_t = [m.group(0) for m in matches]
        low_t = [w.lower().strip(string.punctuation) for w in raw_t]
        n = len(raw_t)
        q_pos = [i for i, w in enumerate(low_t) if w in q_content]
        s_cov = sum(idf.get(w, 1.0) for w in (q_content & set(low_t))) / q_idf_sum
        s_bg = {(low_t[i], low_t[i + 1]) for i in range(n - 1)}
        bg_ov = len(q_bg & s_bg) / max(len(q_bg), 1) if q_bg else 0.0

        spans = set()
        i = 0
        while i < n:
            if raw_t[i] and raw_t[i][0].isupper():
                j = i + 1
                while j < n and j - i < 5:
                    if raw_t[j] and raw_t[j][0].isupper():
                        j += 1
                    elif low_t[j] in {"of", "the", "and", "&"} and j + 1 < n and raw_t[j + 1] and raw_t[j + 1][0].isupper():
                        j += 2
                    else:
                        break
                spans.add((i, j))
                if j - i > 1:
                    spans.add((i, min(j, i + 2)))
                    spans.add((i, i + 1))
                i = j
            else:
                i += 1
        for i, w in enumerate(raw_t):
            if any(c.isdigit() for c in w) or low_t[i] in MONTHS:
                spans.add((i, i + 1))
                if i + 1 < n:
                    spans.add((i, i + 2))
                if i + 2 < n and low_t[i] in MONTHS:
                    spans.add((i, i + 3))
        for qm in QUOTE_RE.finditer(s):
            a_c, b_c = qm.span(1)
            tok_is = [k for k, m in enumerate(matches) if m.start() >= a_c and m.end() <= b_c]
            if tok_is:
                spans.add((tok_is[0], tok_is[-1] + 1))
        for qp in q_pos[:8]:
            for off in [-4, -3, -2, -1, 1, 2, 3]:
                st = qp + off
                if 0 <= st < n:
                    for L in (1, 2, 3, 4, 5):
                        en = st + L
                        if en <= n:
                            spans.add((st, en))
        if not spans:
            spans.add((0, min(n, 3)))

        for (a, b) in spans:
            if b - a > 10:
                continue
            text = s[matches[a].start():matches[b - 1].end()].strip(" ,.;:!?\"'()")
            if not text or len(text) > 100 or text.lower() in seen:
                continue
            seen.add(text.lower())

            sp_low = low_t[a:b]
            sp_raw = raw_t[a:b]
            sp_len = b - a
            q_in = sum(1 for w in sp_low if w in q_content)
            q_in_ratio = q_in / max(sp_len, 1)
            has_cap = int(any(w and w[0].isupper() for w in sp_raw))
            has_mid_cap = int(any(w and w[0].isupper() for k, w in enumerate(sp_raw) if (a + k) > 0))
            all_cap = int(all(w and w[0].isupper() for w in sp_raw if w.isalpha())) if any(w.isalpha() for w in sp_raw) else 0
            has_dig = int(any(any(c.isdigit() for c in w) for w in sp_raw))
            has_year = int(bool(YEAR_RE.search(text)))
            has_month = int(any(w in MONTHS for w in sp_low))
            has_money = int(bool(MONEY_RE.search(text)))
            min_dist = min((min(abs(a - qp), abs((b - 1) - qp)) for qp in q_pos), default=15)
            near_idf = 0.0
            for k in range(max(0, a - 5), min(n, b + 5)):
                if k < a or k >= b:
                    if low_t[k] in q_content:
                        d = (a - k) if k < a else (k - b + 1)
                        near_idf += idf.get(low_t[k], 1.0) / d
            mean_idf = sum(idf.get(w, 1.0) for w in sp_low) / max(sp_len, 1)
            left_q = int(a > 0 and low_t[a - 1] in q_content)
            right_q = int(b < n and low_t[b] in q_content)
            prev_prep = int(a > 0 and low_t[a - 1] in {"in", "at", "on", "of", "by", "to", "from", "for", "as"})
            prev_copula = int(a > 0 and low_t[a - 1] in {"is", "was", "are", "were", "called", "named"})
            starts_stop = int(sp_low[0] in STOP)
            ends_stop = int(sp_low[-1] in STOP)
            starts_cause = int(a > 0 and low_t[a - 1] in {"because", "to", "due", "since"})
            in_quotes = int(a > 0 and '"' in raw_t[a - 1] or (b < n and '"' in raw_t[b]))

            fv = np.array([
                s_score / max(max_bm25, 1e-6),
                float(rank_i),
                s_cov,
                q_cov_ctx,
                bg_ov,
                float(sp_len),
                q_in_ratio,
                float(has_cap),
                float(has_mid_cap),
                float(all_cap),
                float(has_dig),
                float(has_year),
                float(has_month),
                float(has_money),
                float(min_dist),
                near_idf,
                mean_idf,
                float(left_q),
                float(right_q),
                float(prev_prep),
                float(prev_copula),
                float(starts_stop),
                float(ends_stop),
                float(starts_cause),
                float(in_quotes),
                float(q_who * has_mid_cap),
                float(q_when * (has_year or has_month or has_dig)),
                float(q_howmany * (has_dig or has_money)),
                float(q_where * (prev_prep and has_cap)),
                float(q_why * starts_cause),
                float(q_what),
                float(si) / max(len(sents), 1),
            ], dtype=np.float32)
            cands.append((text, fv))

    if not cands:
        return [("", np.zeros(32, dtype=np.float32))], max_bm25, q_cov_ctx, dig_mismatch, q_cap_miss

    if len(cands) > max_cands:
        cands.sort(key=lambda x: (
            x[1][15] - 1.5 * x[1][6] + 0.7 * x[1][25] + 0.9 * x[1][26]
            + 0.9 * x[1][27] + 0.6 * x[1][28] + 0.4 * x[1][20] - 0.08 * x[1][5]
        ), reverse=True)
        cands = cands[:max_cands]
    return cands, max_bm25, q_cov_ctx, dig_mismatch, q_cap_miss


def build_training_data(rows, idf, max_q=16000):
    rng = np.random.default_rng(42)
    idx = np.arange(len(rows))
    if len(rows) > max_q:
        idx = rng.choice(len(rows), size=max_q, replace=False)

    X_span, y_span = [], []
    X_null, y_null = [], []
    for i in idx:
        r = rows[i]
        golds = r["answers"]["text"]
        cands, max_bm25, q_cov_ctx, dig_mm, q_cap_miss = generate_candidates(r["context"], r["question"], idf, top_k_sents=3, max_cands=18)
        if not golds:
            best_fv = cands[0][1]
            X_null.append(np.concatenate([best_fv, [max_bm25, q_cov_ctx, dig_mm, q_cap_miss]]))
            y_null.append(1.0)
            continue
        best_f1 = -1.0
        best_fv = cands[0][1]
        for text, fv in cands:
            f1 = max(compute_f1(g, text) for g in golds)
            X_span.append(fv)
            y_span.append(f1)
            if f1 > best_f1:
                best_f1 = f1
                best_fv = fv
        X_null.append(np.concatenate([best_fv, [max_bm25, q_cov_ctx, dig_mm, q_cap_miss]]))
        y_null.append(0.0)
    return (
        np.asarray(X_span, dtype=np.float32),
        np.asarray(y_span, dtype=np.float32),
        np.asarray(X_null, dtype=np.float32),
        np.asarray(y_null, dtype=np.float32),
    )


def main():
    for ds_name in ["squad_v1", "squad_v2", "adversarial_qa"]:
        t0 = time.time()
        ds_dir = BENCHMARK_ROOT / "extractive_qa" / ds_name
        tr = load_jsonl(ds_dir / "train.jsonl")
        ev = load_jsonl(ds_dir / "validation.jsonl")
        idf = fit_idf(tr)

        is_v2 = (ds_name == "squad_v2")
        if is_v2:
            rng = np.random.default_rng(123)
            perm = rng.permutation(len(tr))
            dev_rows = [tr[i] for i in perm[:3000]]
            fit_rows = [tr[i] for i in perm[3000:]]
        else:
            fit_rows = tr
            dev_rows = []

        X_sp, y_sp, X_nl, y_nl = build_training_data(fit_rows, idf, max_q=14000)

        sc_sp = StandardScaler()
        reg_ridge = Ridge(alpha=15.0, solver="lsqr").fit(sc_sp.fit_transform(X_sp), y_sp)
        reg_et = ExtraTreesRegressor(n_estimators=80, max_depth=18, min_samples_leaf=8, random_state=42, n_jobs=-1).fit(X_sp, y_sp)

        rf_nl = None
        reg_nl = None
        sc_nl = None
        best_th = 0.5
        if is_v2:
            # Train null detector on the predicted-best span (same distribution as eval!)
            sc_nl = StandardScaler()
            reg_nl = Ridge(alpha=20.0, solver="lsqr").fit(sc_nl.fit_transform(X_nl), y_nl)
            rf_nl = RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1).fit(X_nl, y_nl.astype(int))

            dev_info = []
            for r in dev_rows:
                cands, max_bm25, q_cov_ctx, dig_mm, q_cap_miss = generate_candidates(r["context"], r["question"], idf, top_k_sents=3, max_cands=28)
                F = np.asarray([c[1] for c in cands], dtype=np.float32)
                scores = 0.35 * reg_ridge.predict(sc_sp.transform(F)) + 0.65 * reg_et.predict(F)
                bi = int(np.argmax(scores))
                pred_text = cands[bi][0]
                null_in = np.concatenate([cands[bi][1], [max_bm25, q_cov_ctx, dig_mm, q_cap_miss]])[None, :]
                p_null = 0.35 * float(reg_nl.predict(sc_nl.transform(null_in))[0]) + 0.65 * float(rf_nl.predict_proba(null_in)[0, 1])
                golds = r["answers"]["text"] or [""]
                f1_pred = max(compute_f1(g, pred_text) for g in golds)
                f1_null = max(compute_f1(g, "") for g in golds)
                dev_info.append((p_null, f1_pred, f1_null))

            # Search full percentile range of p_null on internal dev (never clips at boundary!)
            p_vals = np.array([x[0] for x in dev_info])
            cand_ths = np.unique(np.quantile(p_vals, np.linspace(0.0, 1.0, 101)))
            best_tot = -1.0
            for th in cand_ths:
                tot = sum(fn if pn >= th else fp for pn, fp, fn in dev_info)
                if tot > best_tot:
                    best_tot = tot
                    best_th = float(th)

        preds = []
        for r in ev:
            cands, max_bm25, q_cov_ctx, dig_mm, q_cap_miss = generate_candidates(r["context"], r["question"], idf, top_k_sents=3, max_cands=28)
            F = np.asarray([c[1] for c in cands], dtype=np.float32)
            scores = 0.35 * reg_ridge.predict(sc_sp.transform(F)) + 0.65 * reg_et.predict(F)
            bi = int(np.argmax(scores))
            pred = cands[bi][0]
            if is_v2:
                null_in = np.concatenate([cands[bi][1], [max_bm25, q_cov_ctx, dig_mm, q_cap_miss]])[None, :]
                p_null = 0.35 * float(reg_nl.predict(sc_nl.transform(null_in))[0]) + 0.65 * float(rf_nl.predict_proba(null_in)[0, 1])
                if p_null >= best_th:
                    pred = ""
            preds.append(pred)

        f1, em = eval_qa(ev, preds)
        save_result(
            iteration=3,
            category="extractive_qa",
            dataset=ds_name,
            method="BM25 top-3 + rich span gen(32f) + Ridge(lsqr)+ExtraTrees reranker" + (f" + quantile-tuned null RF/Ridge(th={best_th:.3f})" if is_v2 else ""),
            eval_split="validation",
            num_train=len(tr),
            num_eval=len(ev),
            metrics={"f1": f1, "em": em},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
