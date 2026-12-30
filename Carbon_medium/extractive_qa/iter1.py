import collections
import math
import multiprocessing as mp
import os
import re
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_TOK_RE = re.compile(r"[A-Za-z0-9]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_G_IDF = None
_G_STOP = None
_G_AVGDL = 25.0


def tokenize_with_spans(text):
    out = []
    for m in _TOK_RE.finditer(text):
        out.append((m.group(0).lower(), m.start(), m.end()))
    return out


def split_sentences_with_spans(context):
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


def fit_corpus_idf(train_rows):
    df = collections.Counter()
    n_docs = 0
    total_sent_len = 0
    seen_contexts = set()
    for r in train_rows:
        ctx = r["context"]
        if ctx not in seen_contexts:
            seen_contexts.add(ctx)
            for s_txt, _, _ in split_sentences_with_spans(ctx):
                toks = [t[0] for t in tokenize_with_spans(s_txt)]
                if not toks:
                    continue
                n_docs += 1
                total_sent_len += len(toks)
                df.update(set(toks))
        q_toks = [t[0] for t in tokenize_with_spans(r["question"])]
        if q_toks:
            n_docs += 1
            df.update(set(q_toks))

    idf = {}
    for w, c in df.items():
        idf[w] = math.log((n_docs - c + 0.5) / (c + 0.5) + 1.0)
    # Induce stopwords purely from corpus document frequency (>15% of sentences/questions)
    stop = {w for w, c in df.items() if c > 0.15 * n_docs}
    avgdl = total_sent_len / max(1, len(seen_contexts) * 4)
    return idf, stop, max(10.0, avgdl)


def _init_worker(idf, stop, avgdl):
    global _G_IDF, _G_STOP, _G_AVGDL
    _G_IDF = idf
    _G_STOP = stop
    _G_AVGDL = avgdl


def score_example(item):
    context, question = item
    idf = _G_IDF
    stop = _G_STOP
    avgdl = _G_AVGDL
    default_idf = math.log(1000.0)

    q_toks_all = [t[0] for t in tokenize_with_spans(question)]
    q_content = [w for w in q_toks_all if w not in stop]
    if not q_content:
        q_content = q_toks_all
    q_set = set(q_content)
    q_all_set = set(q_toks_all)

    sents = split_sentences_with_spans(context)
    k1, b = 1.5, 0.75

    sent_scores = []
    for s_txt, s_off, _ in sents:
        toks = tokenize_with_spans(s_txt)
        if not toks:
            continue
        dl = len(toks)
        tf = collections.Counter(t[0] for t in toks)
        bm25 = 0.0
        for qw in q_set:
            f = tf.get(qw, 0)
            if f > 0:
                w_idf = idf.get(qw, default_idf)
                bm25 += w_idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        sent_scores.append((bm25, s_off, toks))

    if not sent_scores:
        return ("", 0.0)

    sent_scores.sort(key=lambda x: x[0], reverse=True)
    best_span_text = ""
    best_total_score = -1e9

    for bm25, s_off, toks in sent_scores[:2]:
        n = len(toks)
        anchor_pos = [idx for idx, (w, _, _) in enumerate(toks) if w in q_set]
        for i in range(n):
            if toks[i][0] in stop:
                continue
            max_j = min(n, i + 8)
            novel_idf = 0.0
            q_overlap_pen = 0.0
            for j in range(i, max_j):
                wj = toks[j][0]
                if wj in q_set:
                    q_overlap_pen += idf.get(wj, default_idf)
                elif wj not in stop:
                    novel_idf += idf.get(wj, default_idf)
                if toks[j][0] in stop and j > i:
                    continue
                span_len = j - i + 1
                if anchor_pos:
                    center = 0.5 * (i + j)
                    min_dist = min(abs(center - ap) for ap in anchor_pos)
                    prox = 1.0 / (1.0 + 0.35 * min_dist)
                else:
                    prox = 0.1
                span_score = bm25 + 1.8 * prox * (novel_idf / math.sqrt(span_len)) - 0.8 * q_overlap_pen - 0.12 * span_len
                if span_score > best_total_score:
                    best_total_score = span_score
                    c_start = s_off + toks[i][1]
                    c_end = s_off + toks[j][2]
                    best_span_text = context[c_start:c_end]

    if not best_span_text:
        _, s_off, toks = sent_scores[0]
        best_span_text = context[s_off + toks[0][1] : s_off + toks[min(len(toks) - 1, 2)][2]]
        best_total_score = sent_scores[0][0]

    # Normalize score by question IDF sum for answerability thresholding
    q_idf_sum = sum(idf.get(w, default_idf) for w in q_set) + 1e-6
    norm_conf = sent_scores[0][0] / q_idf_sum
    return (best_span_text, norm_conf)


def predict_batch(rows, idf, stop, avgdl):
    items = [(r["context"], r["question"]) for r in rows]
    with mp.Pool(processes=min(16, os.cpu_count() or 4), initializer=_init_worker, initargs=(idf, stop, avgdl)) as pool:
        res = pool.map(score_example, items, chunksize=256)
    return res


def run_qa_dataset(dataset, is_v2=False):
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "extractive_qa", dataset)
    train_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    eval_rows = common.load_jsonl(os.path.join(dpath, "validation.jsonl"))

    if is_v2:
        # Carve internal 10% dev split strictly from train.jsonl to calibrate null threshold
        rng = np.random.RandomState(42)
        perm = rng.permutation(len(train_rows))
        n_dev = int(0.10 * len(train_rows))
        dev_idx = set(perm[:n_dev].tolist())
        sub_train = [r for i, r in enumerate(train_rows) if i not in dev_idx]
        sub_dev = [r for i, r in enumerate(train_rows) if i in dev_idx]

        idf_sub, stop_sub, avgdl_sub = fit_corpus_idf(sub_train)
        dev_out = predict_batch(sub_dev, idf_sub, stop_sub, avgdl_sub)
        dev_golds = [r["answers"]["text"] for r in sub_dev]
        best_th = 0.0
        best_f1 = -1.0
        for th in np.linspace(0.05, 1.20, 48):
            preds_th = [txt if conf >= th else "" for txt, conf in dev_out]
            f1 = common.eval_squad(dev_golds, preds_th, is_v2=True)["f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        print(f"  [squad_v2 internal train-dev] calibrated null threshold={best_th:.4f} (dev F1={best_f1:.2f})")
    else:
        best_th = -1e9

    idf, stop, avgdl = fit_corpus_idf(train_rows)
    eval_out = predict_batch(eval_rows, idf, stop, avgdl)
    preds = [txt if conf >= best_th else "" for txt, conf in eval_out]
    golds = [r["answers"]["text"] for r in eval_rows]

    metrics = common.eval_squad(golds, preds, is_v2=is_v2)
    method_desc = (
        "Train-IDF Okapi BM25 Sentence Retrieval + Anchor-Proximity Span Extractor"
        + (" + Train-Dev Calibrated Null Threshold" if is_v2 else "")
    )
    common.save_result(
        iteration=1,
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
