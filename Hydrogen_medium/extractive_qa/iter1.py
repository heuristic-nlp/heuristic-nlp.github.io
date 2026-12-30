import argparse
import json
import math
import os
import re
import string
import time
from collections import Counter
from multiprocessing import Pool
import numpy as np

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter1'

DATASETS = {
    'squad_v1': ('train.jsonl', 'validation.jsonl', 'validation', False),
    'squad_v2': ('train.jsonl', 'validation.jsonl', 'validation', True),
    'adversarial_qa': ('train.jsonl', 'validation.jsonl', 'validation', False),
}

ARTICLES_RE = re.compile(r'\b(a|an|the)\b', re.UNICODE)
PUNCT_TABLE = str.maketrans('', '', string.punctuation)
SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')
TOKEN_SPAN_RE = re.compile(r'\w+|[^\w\s]')

STOPWORDS = {
    'the', 'a', 'an', 'of', 'in', 'to', 'and', 'is', 'was', 'are', 'were', 'for',
    'on', 'with', 'as', 'by', 'at', 'from', 'that', 'this', 'it', 'be', 'or', 'which',
    'what', 'who', 'whom', 'whose', 'when', 'where', 'why', 'how', 'did', 'do', 'does',
    'has', 'have', 'had', 'been', 'will', 'would', 'can', 'could', 'there', 'their'
}

def normalize_answer(s):
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_articles(text):
        return ARTICLES_RE.sub(' ', text)
    def remove_punc(text):
        return text.translate(PUNCT_TABLE)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score_squad(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return int(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)

def exact_match_score(prediction, ground_truth):
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    if not ground_truths:
        ground_truths = ['']
    return max(metric_fn(prediction, gt) for gt in ground_truths)

def tokenize_with_spans(text):
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_SPAN_RE.finditer(text)]

_G_IDF = None
_G_DEF_IDF = 1.0
_G_HAS_NULL = False
_G_NULL_THRESH = -1e9

def _init_worker(idf_map, def_idf, has_null, null_thresh):
    global _G_IDF, _G_DEF_IDF, _G_HAS_NULL, _G_NULL_THRESH
    _G_IDF = idf_map
    _G_DEF_IDF = def_idf
    _G_HAS_NULL = has_null
    _G_NULL_THRESH = null_thresh

def detect_qtype(q_lower):
    if q_lower.startswith('who') or ' who ' in q_lower or q_lower.startswith('whom') or q_lower.startswith('whose'):
        return 'PERSON'
    if q_lower.startswith('when') or 'what year' in q_lower or 'what date' in q_lower or 'which year' in q_lower:
        return 'DATE'
    if q_lower.startswith('how many') or q_lower.startswith('how much') or q_lower.startswith('how old') or q_lower.startswith('how long'):
        return 'NUM'
    if q_lower.startswith('where') or 'what city' in q_lower or 'what country' in q_lower or 'which country' in q_lower:
        return 'LOC'
    return 'OTHER'

def score_and_predict(item):
    context, question = item
    q_lower = question.lower().strip()
    q_toks = [t.lower() for t in TOKEN_SPAN_RE.findall(question) if t.isalnum()]
    q_content = [t for t in q_toks if t not in STOPWORDS]
    if not q_content:
        q_content = q_toks
    q_set = set(q_content)
    q_bigrams = set(zip(q_toks, q_toks[1:]))
    qtype = detect_qtype(q_lower)

    sents = SENT_SPLIT_RE.split(context)
    if not sents:
        return '', 0.0

    best_sent = sents[0]
    best_sent_score = -1e9
    best_sent_toks = []
    best_matched_idx = []

    q_idf_sum = sum(_G_IDF.get(t, _G_DEF_IDF) for t in q_set) + 1e-9

    for sent in sents:
        toks = tokenize_with_spans(sent)
        if not toks:
            continue
        lows = [t[0].lower() for t in toks]
        low_set = set(lows)
        matched = [w for w in q_set if w in low_set]
        uni_score = sum(_G_IDF.get(w, _G_DEF_IDF) for w in matched) / q_idf_sum

        s_bigrams = set(zip(lows, lows[1:]))
        bi_score = len(q_bigrams & s_bigrams) / max(1, len(q_bigrams))

        # Penalize very long sentences slightly
        len_norm = 1.0 / (1.0 + 0.005 * len(toks))
        s_score = (uni_score + 0.35 * bi_score) * len_norm

        if s_score > best_sent_score:
            best_sent_score = s_score
            best_sent = sent
            best_sent_toks = toks
            best_matched_idx = [i for i, lw in enumerate(lows) if lw in q_set]

    if not best_sent_toks:
        return '', 0.0

    n = len(best_sent_toks)
    best_span_score = -1e9
    best_span_text = best_sent_toks[0][0]

    for i in range(n):
        w0 = best_sent_toks[i][0]
        if not any(c.isalnum() for c in w0):
            continue
        for L in range(1, min(9, n - i + 1)):
            j = i + L - 1
            wj = best_sent_toks[j][0]
            if not any(c.isalnum() for c in wj):
                continue
            span_toks = [best_sent_toks[k][0] for k in range(i, j + 1)]
            span_lows = [t.lower() for t in span_toks]

            # Avoid spans that are purely stopwords
            non_stop = [w for w in span_lows if w not in STOPWORDS and any(c.isalnum() for c in w)]
            if not non_stop:
                continue

            # Overlap with question content words (penalize copying question)
            q_overlap = sum(1 for w in span_lows if w in q_set) / L
            # Proximity to nearest matched question token outside span
            if best_matched_idx:
                min_dist = min(
                    0 if i <= idx <= j else min(abs(i - idx), abs(idx - j))
                    for idx in best_matched_idx
                )
                # Prefer close but not identical (min_dist >= 1)
                prox = 1.0 / (1.0 + 0.25 * min_dist) if min_dist > 0 else 0.35
            else:
                prox = 0.2

            idf_val = sum(_G_IDF.get(w, _G_DEF_IDF) for w in non_stop if w not in q_set) / max(1, L)
            type_bonus = 0.0
            has_digit = any(any(c.isdigit() for c in t) for t in span_toks)
            cap_ratio = sum(1 for t in span_toks if t[0].isupper()) / L

            if qtype in ('PERSON', 'LOC') and cap_ratio >= 0.5:
                type_bonus += 0.6
            elif qtype in ('DATE', 'NUM') and has_digit:
                type_bonus += 0.8
            elif cap_ratio >= 0.6:
                type_bonus += 0.15

            len_pen = 0.04 * (L - 1)
            score = 1.5 * prox + 0.15 * idf_val + type_bonus - 1.2 * q_overlap - len_pen

            if score > best_span_score:
                best_span_score = score
                s_char = best_sent_toks[i][1]
                e_char = best_sent_toks[j][2]
                best_span_text = best_sent[s_char:e_char]

    total_conf = best_sent_score
    if _G_HAS_NULL and total_conf < _G_NULL_THRESH:
        return '', total_conf
    return best_span_text, total_conf

def load_qa(path):
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            items.append((row['context'], row['question'], row['answers']['text']))
    return items

def run_dataset(dataset):
    train_file, eval_file, eval_split, has_null = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'extractive_qa', dataset)
    t0 = time.time()

    train_items = load_qa(os.path.join(d_dir, train_file))
    eval_items = load_qa(os.path.join(d_dir, eval_file))

    # Fit IDF on train contexts + questions
    df = Counter()
    seen_contexts = set()
    N = 0
    for ctx, q, _ in train_items:
        if ctx not in seen_contexts:
            seen_contexts.add(ctx)
            N += 1
            for w in set(t.lower() for t in TOKEN_SPAN_RE.findall(ctx) if t.isalnum()):
                df[w] += 1
        N += 1
        for w in set(t.lower() for t in TOKEN_SPAN_RE.findall(q) if t.isalnum()):
            df[w] += 1
    idf_map = {w: math.log((N + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    def_idf = math.log(N + 1.0) + 1.0

    null_thresh = -1e9
    if has_null:
        # Tune null threshold strictly on an internal 4000-example slice of train.jsonl
        dev_slice = train_items[:4000]
        with Pool(16, initializer=_init_worker, initargs=(idf_map, def_idf, False, -1e9)) as pool:
            dev_preds = pool.map(score_and_predict, [(c, q) for c, q, _ in dev_slice], chunksize=100)
        best_f1 = -1.0
        scores = sorted(set(round(sc, 3) for _, sc in dev_preds))
        cand_threshs = np.quantile([sc for _, sc in dev_preds], np.linspace(0.05, 0.75, 29))
        for th in cand_threshs:
            f1s = []
            for (pred, sc), (_, _, gts) in zip(dev_preds, dev_slice):
                p = '' if sc < th else pred
                f1s.append(metric_max_over_ground_truths(f1_score_squad, p, gts))
            m = float(np.mean(f1s))
            if m > best_f1:
                best_f1 = m
                null_thresh = float(th)

    with Pool(16, initializer=_init_worker, initargs=(idf_map, def_idf, has_null, null_thresh)) as pool:
        eval_preds = pool.map(score_and_predict, [(c, q) for c, q, _ in eval_items], chunksize=100)

    f1_list, em_list = [], []
    for (pred, _), (_, _, gts) in zip(eval_preds, eval_items):
        f1_list.append(metric_max_over_ground_truths(f1_score_squad, pred, gts))
        em_list.append(metric_max_over_ground_truths(exact_match_score, pred, gts))

    f1 = float(np.mean(f1_list) * 100.0)
    em = float(np.mean(em_list) * 100.0)
    elapsed = time.time() - t0

    res = {
        'iteration': 1,
        'category': 'extractive_qa',
        'dataset': dataset,
        'method': 'IDF sentence retrieval + proximity/answer-type span scoring' + (' + train-dev null threshold' if has_null else ''),
        'eval_split': eval_split,
        'num_train': len(train_items),
        'num_eval': len(eval_items),
        'metrics': {'f1': round(f1, 5), 'em': round(em, 5)},
        'elapsed_sec': round(elapsed, 2),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f'extractive_qa__{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f'[iter1][extractive_qa/{dataset}] f1={f1:.3f}, em={em:.3f} ({elapsed:.2f}s)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
