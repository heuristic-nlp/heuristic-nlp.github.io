#!/usr/bin/env python3
"""Iter 1 (Extractive QA): IDF Sentence Retrieval + Heuristic Non-Question Span Extraction (No NN, No GD)."""
import collections, math, re, sys, time

sys.path.insert(0, "/path/to/heuristic-nlp/Neon_medium")
from eval_utils import load_task_splits, evaluate_squad, save_hl_result

STOP = {"the","a","an","is","are","was","were","in","on","at","to","of","for","and","or","by","with","as","from","that","this","it","be","has","have","had","do","does","did","what","which","who","whom","where","when","why","how","many","much"}
TOK_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
SENT_RE = re.compile(r"(?<=[.!?])\s+")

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

    preds = {}
    is_v2 = (name == "squad_v2")
    for r in eval_rows:
        q_toks = [t.lower() for t in TOK_RE.findall(r["question"]) if t.lower() not in STOP]
        q_set = set(q_toks)
        q_idf_sum = sum(idf.get(w, 2.0) for w in q_set) + 1e-6

        sents = SENT_RE.split(r["context"].strip())
        best_sent = sents[0] if sents else ""
        best_score = -1.0
        for s in sents:
            s_set = set(t.lower() for t in TOK_RE.findall(s))
            ov = sum(idf.get(w, 2.0) for w in (q_set & s_set)) / q_idf_sum
            if ov > best_score:
                best_score = ov
                best_sent = s

        if is_v2 and best_score < 0.45:
            preds[r["id"]] = ""
            continue

        raw_toks = [(m.group(0), m.start(), m.end()) for m in TOK_RE.finditer(best_sent)]
        best_span = ""
        best_sp_score = -1.0
        for i in range(len(raw_toks)):
            if raw_toks[i][0].lower() in q_set or raw_toks[i][0].lower() in STOP:
                continue
            for j in range(i, min(len(raw_toks), i + 4)):
                tok_l = raw_toks[j][0].lower()
                if tok_l in q_set:
                    break
                span_toks = [raw_toks[k][0] for k in range(i, j + 1)]
                sc = sum(idf.get(t.lower(), 2.0) for t in span_toks if t.lower() not in STOP) / (len(span_toks) ** 0.5)
                if sc > best_sp_score:
                    best_sp_score = sc
                    best_span = best_sent[raw_toks[i][1]:raw_toks[j][2]]
        preds[r["id"]] = best_span

    metrics = evaluate_squad(eval_rows, preds)
    save_hl_result(1, "extractive_qa", name, "IDF Sent-Retrieval + Non-Q Contiguous Span Heuristic", eval_split, len(train_rows), len(eval_rows), metrics, time.time() - t0)

if __name__ == "__main__":
    for ds in ["adversarial_qa", "squad_v1", "squad_v2"]:
        run_dataset(ds)
