import math
import re
import string
import sys
import time
from collections import Counter
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_jsonl, save_result

ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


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
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def eval_qa(rows, preds):
    em_sum = 0.0
    f1_sum = 0.0
    for r, pred in zip(rows, preds):
        golds = r["answers"]["text"]
        if not golds:
            golds = [""]
        em_sum += max(compute_exact(g, pred) for g in golds)
        f1_sum += max(compute_f1(g, pred) for g in golds)
    n = max(len(rows), 1)
    return 100.0 * f1_sum / n, 100.0 * em_sum / n


def tokenize_lc(s):
    return [w.lower() for w in WORD_RE.findall(s)]


def predict_span_simple(context, question, idf):
    sents = [s.strip() for s in SENT_SPLIT_RE.split(context) if s.strip()]
    if not sents:
        return "", 0.0
    q_toks = set(tokenize_lc(question))
    best_s = sents[0]
    best_score = -1.0
    for s in sents:
        s_toks = set(tokenize_lc(s))
        overlap = sum(idf.get(w, 1.0) for w in (q_toks & s_toks))
        denom = math.sqrt(len(s_toks) + 1.0)
        sc = overlap / denom
        if sc > best_score:
            best_score = sc
            best_s = s

    # Extract compact non-overlapping window inside best sentence
    tokens = list(re.finditer(r"\S+", best_s))
    if not tokens:
        return "", 0.0
    lowers = [m.group(0).lower().strip(string.punctuation) for m in tokens]
    if len(tokens) <= 5:
        return best_s, best_score

    best_span = (0, min(3, len(tokens) - 1))
    best_wscore = -1e9
    for i in range(len(tokens)):
        # Score windows of length 1..4 based on proximity to matched q words & low q overlap
        for L in range(1, 5):
            j = i + L
            if j > len(tokens):
                break
            span_w = lowers[i:j]
            q_in = sum(1 for w in span_w if w in q_toks)
            near = 0.0
            for k in range(max(0, i - 4), min(len(tokens), j + 4)):
                if k < i or k >= j:
                    if lowers[k] in q_toks:
                        dist = (i - k) if k < i else (k - j + 1)
                        near += idf.get(lowers[k], 1.0) / dist
            sc = near - 1.2 * q_in - 0.1 * L
            if sc > best_wscore:
                best_wscore = sc
                best_span = (i, j - 1)
    start_c = tokens[best_span[0]].start()
    end_c = tokens[best_span[1]].end()
    return best_s[start_c:end_c].strip(string.punctuation + " "), best_score


def fit_idf(rows):
    df = Counter()
    for r in rows:
        seen = set(tokenize_lc(r["context"]))
        for w in seen:
            df[w] += 1
    N = len(rows)
    return {w: math.log((N + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}


def main():
    for ds_name in ["squad_v1", "squad_v2", "adversarial_qa"]:
        t0 = time.time()
        ds_dir = BENCHMARK_ROOT / "extractive_qa" / ds_name
        tr = load_jsonl(ds_dir / "train.jsonl")
        ev = load_jsonl(ds_dir / "validation.jsonl")
        idf = fit_idf(tr)

        threshold = -1.0
        if ds_name == "squad_v2":
            # Tune null threshold on internal 10% dev split from train.jsonl
            dev = tr[-5000:]
            dev_scores = []
            for r in dev:
                pred, sc = predict_span_simple(r["context"], r["question"], idf)
                golds = r["answers"]["text"] or [""]
                f1_pred = max(compute_f1(g, pred) for g in golds)
                f1_null = max(compute_f1(g, "") for g in golds)
                dev_scores.append((sc, f1_pred, f1_null))
            best_th = 0.0
            best_f1 = -1.0
            for th in [x * 0.25 for x in range(0, 25)]:
                tot = sum(fp if sc >= th else fn for sc, fp, fn in dev_scores)
                if tot > best_f1:
                    best_f1 = tot
                    best_th = th
            threshold = best_th

        preds = []
        for r in ev:
            pred, sc = predict_span_simple(r["context"], r["question"], idf)
            if ds_name == "squad_v2" and sc < threshold:
                pred = ""
            preds.append(pred)

        f1, em = eval_qa(ev, preds)
        save_result(
            iteration=1,
            category="extractive_qa",
            dataset=ds_name,
            method="IDF sentence selection + proximity non-question span window" + (f" (dev-tuned null th={threshold:.2f})" if ds_name == "squad_v2" else ""),
            eval_split="validation",
            num_train=len(tr),
            num_eval=len(ev),
            metrics={"f1": f1, "em": em},
            elapsed_sec=time.time() - t0,
        )


if __name__ == "__main__":
    main()
