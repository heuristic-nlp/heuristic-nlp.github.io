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
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, ExtraTreesClassifier
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.preprocessing import StandardScaler

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter3'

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
    'has', 'have', 'had', 'been', 'will', 'would', 'can', 'could', 'there', 'their', 'they',
    'he', 'she', 'his', 'her', 'its', 'than', 'then', 'into', 'about', 'over'
}
BOUNDARY_WORDS = {'in', 'on', 'at', 'by', 'from', 'to', 'of', 'for', 'with', 'as', 'into', 'during', 'between', 'under', 'is', 'was', 'are', 'were', 'called', 'named', 'known', ',', '.', ';', ':', '(', ')'}

def normalize_answer(s):
    return ' '.join(ARTICLES_RE.sub(' ', s.lower().translate(PUNCT_TABLE)).split())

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

def char_3grams(w):
    return {w} if len(w) <= 3 else {w[i:i+3] for i in range(len(w) - 2)}

def detect_qtype_idx(q_lower):
    if q_lower.startswith('who') or ' who ' in q_lower or q_lower.startswith('whom') or q_lower.startswith('whose'):
        return 0
    if q_lower.startswith('when') or 'what year' in q_lower or 'what date' in q_lower or 'which year' in q_lower:
        return 1
    if q_lower.startswith('where') or 'what city' in q_lower or 'what country' in q_lower or 'which country' in q_lower:
        return 2
    if q_lower.startswith('how many') or q_lower.startswith('how much') or q_lower.startswith('how old') or q_lower.startswith('how long') or 'what percentage' in q_lower:
        return 3
    if q_lower.startswith('what') or q_lower.startswith('which'):
        return 4
    if q_lower.startswith('why'):
        return 5
    return 6

_G_IDF = None
_G_DEF_IDF = 1.0

def _init_worker(idf_map, def_idf):
    global _G_IDF, _G_DEF_IDF
    _G_IDF = idf_map
    _G_DEF_IDF = def_idf

def extract_candidates_for_item(args):
    context, question, gold_answers, is_train = args
    q_lower = question.lower().strip()
    q_toks_raw = [t for t in TOKEN_SPAN_RE.findall(question) if any(c.isalnum() for c in t)]
    q_toks = [t.lower() for t in q_toks_raw]
    q_content = [t for t in q_toks if t not in STOPWORDS] or q_toks
    q_set = set(q_content)
    q_all_set = set(q_toks)
    q_bigrams = set(zip(q_toks, q_toks[1:]))
    q_caps = {t.lower() for t in q_toks_raw[1:] if t[0].isupper()}
    q_nums = {t for t in q_toks if any(c.isdigit() for c in t)}
    q_c3 = [char_3grams(w) for w in q_content if len(w) >= 4]
    qtype = detect_qtype_idx(q_lower)
    q_idf_sum = sum(_G_IDF.get(t, _G_DEF_IDF) for t in q_set) + 1e-9

    sents = SENT_SPLIT_RE.split(context)
    if not sents:
        return [], np.zeros((0, 36), dtype=np.float32), []

    sent_infos = []
    avg_sl = 22.0
    for s_idx, sent in enumerate(sents):
        toks = tokenize_with_spans(sent)
        if not toks:
            continue
        lows = [t[0].lower() for t in toks]
        low_cnt = Counter(lows)
        low_set = set(lows)
        # BM25-like sentence score
        bm25 = 0.0
        k1, b = 1.2, 0.5
        dl_norm = 1.0 - b + b * (len(toks) / avg_sl)
        for w in q_set:
            tf = low_cnt.get(w, 0)
            if tf > 0:
                idf = _G_IDF.get(w, _G_DEF_IDF)
                bm25 += idf * (tf * (k1 + 1.0)) / (tf + k1 * dl_norm)
        bm25 /= q_idf_sum

        s_bigrams = set(zip(lows, lows[1:]))
        bi_score = len(q_bigrams & s_bigrams) / max(1, len(q_bigrams))
        cap_match = len(q_caps & low_set) / max(1, len(q_caps)) if q_caps else 0.0
        num_match = len(q_nums & low_set) / max(1, len(q_nums)) if q_nums else 0.0

        # Soft char-3gram match for typo/morphological variants
        soft_match = 0.0
        if q_c3:
            s_c3 = [char_3grams(w) for w in low_set if len(w) >= 4]
            if s_c3:
                soft_match = sum(max(len(qg & sg) / max(1, len(qg | sg)) for sg in s_c3) for qg in q_c3) / len(q_c3)

        s_score = bm25 + 0.35 * bi_score + 0.25 * cap_match + 0.25 * num_match + 0.2 * soft_match
        sent_infos.append((s_score, bm25, soft_match, s_idx, sent, toks, lows))

    if not sent_infos:
        return [], np.zeros((0, 36), dtype=np.float32), []

    sent_infos.sort(key=lambda x: x[0], reverse=True)
    top_sents = sent_infos[:3]
    best_sent_score = top_sents[0][0]

    cand_texts = []
    cand_feats = []
    cand_targets = []

    for rank_s, (s_score, bm25, soft_m, s_idx, sent, toks, lows) in enumerate(top_sents):
        n = len(toks)
        matched_idx = [k for k, lw in enumerate(lows) if lw in q_set]
        spans = set()
        k = 0
        while k < n:
            if toks[k][0][0].isupper() or any(c.isdigit() for c in toks[k][0]):
                end_k = k
                while end_k + 1 < n and end_k - k < 7 and (toks[end_k + 1][0][0].isupper() or any(c.isdigit() for c in toks[end_k + 1][0]) or toks[end_k + 1][0].lower() in {'of', 'the', 'and', '-', ','}):
                    end_k += 1
                for e in range(k, min(n, end_k + 1)):
                    spans.add((k, e))
                k = end_k + 1
            else:
                k += 1

        anchors = matched_idx if matched_idx else list(range(0, n, 3))
        seen_a = set()
        for a in anchors:
            for i in range(max(0, a - 6), min(n, a + 6)):
                if i in seen_a:
                    continue
                seen_a.add(i)
                for L in range(1, min(10, n - i + 1)):
                    spans.add((i, i + L - 1))

        span_list = list(spans)
        if len(span_list) > 70:
            if matched_idx:
                span_list.sort(key=lambda se: min(abs(se[0] - idx) for idx in matched_idx))
            span_list = span_list[:70]

        for i, j in span_list:
            w0, wj = toks[i][0], toks[j][0]
            if not any(c.isalnum() for c in w0) or not any(c.isalnum() for c in wj):
                continue
            L = j - i + 1
            span_toks = [toks[k][0] for k in range(i, j + 1)]
            span_lows = lows[i:j + 1]
            non_stop = [w for w in span_lows if w not in STOPWORDS and any(c.isalnum() for c in w)]
            if not non_stop:
                continue

            q_overlap_ratio = sum(1 for w in span_lows if w in q_set) / L
            q_all_ratio = sum(1 for w in span_lows if w in q_all_set) / L

            if matched_idx:
                left_dists = [i - idx for idx in matched_idx if idx < i]
                right_dists = [idx - j for idx in matched_idx if idx > j]
                d_left = min(left_dists) if left_dists else 50
                d_right = min(right_dists) if right_dists else 50
                d_min = 0 if any(i <= idx <= j for idx in matched_idx) else min(d_left, d_right)
                bridged = 1.0 if (left_dists and right_dists and d_left <= 4 and d_right <= 4) else 0.0
            else:
                d_left, d_right, d_min, bridged = 50, 50, 50, 0.0

            prox_left = 1.0 / (1.0 + 0.3 * d_left)
            prox_right = 1.0 / (1.0 + 0.3 * d_right)
            prox_min = 1.0 / (1.0 + 0.3 * d_min)

            idf_non_q = sum(_G_IDF.get(w, _G_DEF_IDF) for w in non_stop if w not in q_set) / L
            has_digit = 1.0 if any(any(c.isdigit() for c in t) for t in span_toks) else 0.0
            is_year = 1.0 if any(len(t) == 4 and t.isdigit() and (t.startswith('19') or t.startswith('20') or t.startswith('18')) for t in span_toks) else 0.0
            cap_ratio = sum(1 for t in span_toks if t[0].isupper()) / L
            all_cap = 1.0 if all(t[0].isupper() for t in span_toks if any(c.isalpha() for c in t)) else 0.0

            prev_word = lows[i - 1] if i > 0 else '<BOS>'
            next_word = lows[j + 1] if j + 1 < n else '<EOS>'
            prev_prep = 1.0 if prev_word in {'in', 'on', 'at', 'by', 'from', 'to', 'of', 'for', 'with', 'as', 'into', 'during', 'between', 'under'} else 0.0
            prev_det = 1.0 if prev_word in {'the', 'a', 'an'} else 0.0
            clean_left = 1.0 if (i == 0 or prev_word in BOUNDARY_WORDS) else 0.0
            clean_right = 1.0 if (j == n - 1 or next_word in BOUNDARY_WORDS) else 0.0
            in_quotes = 1.0 if (prev_word in {'"', "'", '``'} or next_word in {'"', "'", "''"}) else 0.0
            in_parens = 1.0 if (prev_word == '(' or next_word == ')') else 0.0

            qt_vec = [1.0 if qtype == idx else 0.0 for idx in range(7)]
            inter_who_cap = qt_vec[0] * cap_ratio
            inter_when_dig = qt_vec[1] * (has_digit + is_year)
            inter_where_cap = qt_vec[2] * cap_ratio * prev_prep
            inter_num_dig = qt_vec[3] * has_digit

            feat = [
                s_score, bm25, soft_m, float(rank_s), s_score / (best_sent_score + 1e-6), s_idx / max(1, len(sents)),
                prox_left, prox_right, prox_min, bridged,
                q_overlap_ratio, q_all_ratio, idf_non_q,
                float(L), float(len(non_stop)),
                has_digit, is_year, cap_ratio, all_cap,
                prev_prep, prev_det, clean_left, clean_right, in_quotes, in_parens,
                inter_who_cap, inter_when_dig, inter_where_cap, inter_num_dig,
            ] + qt_vec

            span_text = sent[toks[i][1]:toks[j][2]]
            cand_texts.append((span_text, s_score, len(q_caps - set(lows)) / max(1, len(q_caps)), len(q_nums - set(lows)) / max(1, len(q_nums))))
            cand_feats.append(feat)
            if is_train and gold_answers:
                cand_targets.append(metric_max_over_ground_truths(f1_score_squad, span_text, gold_answers))
            else:
                cand_targets.append(0.0)

    if not cand_feats:
        return [], np.zeros((0, 36), dtype=np.float32), []
    return cand_texts, np.array(cand_feats, dtype=np.float32), cand_targets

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

    rng = np.random.RandomState(42)
    ans_indices = [i for i, (_, _, gts) in enumerate(train_items) if len(gts) > 0]
    if len(ans_indices) > 10000:
        ans_indices = rng.choice(ans_indices, size=10000, replace=False).tolist()
    train_sub = [(train_items[i][0], train_items[i][1], train_items[i][2], True) for i in ans_indices]

    with Pool(8, initializer=_init_worker, initargs=(idf_map, def_idf)) as pool:
        tr_cands = pool.map(extract_candidates_for_item, train_sub, chunksize=100)

    X_tr_list, y_tr_list = [], []
    for _, feats, targets in tr_cands:
        if len(feats) > 0:
            X_tr_list.append(feats)
            y_tr_list.extend(targets)
    X_tr = np.vstack(X_tr_list)
    y_tr = np.array(y_tr_list, dtype=np.float32)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)

    et_reg = ExtraTreesRegressor(n_estimators=100, max_depth=15, min_samples_leaf=6, n_jobs=8, random_state=42).fit(X_tr, y_tr)
    rf_reg = RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=6, n_jobs=8, random_state=42).fit(X_tr, y_tr)
    ridge_reg = Ridge(alpha=20.0, solver='lsqr').fit(X_tr_sc, y_tr)

    def predict_span_scores(feats):
        return 0.45 * et_reg.predict(feats) + 0.35 * rf_reg.predict(feats) + 0.20 * ridge_reg.predict(scaler.transform(feats))

    null_clf = None
    null_ridge = None
    null_scaler = None
    null_thresh = 0.5
    if has_null:
        all_idx = rng.permutation(len(train_items))[:10000]
        tr_null_items = [(train_items[i][0], train_items[i][1], train_items[i][2], False) for i in all_idx]
        with Pool(8, initializer=_init_worker, initargs=(idf_map, def_idf)) as pool:
            null_cands = pool.map(extract_candidates_for_item, tr_null_items, chunksize=100)

        meta_X, meta_y, top_preds = [], [], []
        for idx_i, (cands, feats, _) in zip(all_idx, null_cands):
            gts = train_items[idx_i][2]
            is_imp = 1 if len(gts) == 0 else 0
            if len(feats) == 0:
                meta_X.append([0.0] * 10)
                top_preds.append('')
            else:
                sc = predict_span_scores(feats)
                best_k = int(np.argmax(sc))
                txt, s_sc, miss_cap, miss_num = cands[best_k]
                sc_sorted = np.sort(sc)
                margin = float(sc_sorted[-1] - sc_sorted[-2]) if len(sc_sorted) > 1 else 0.0
                meta_X.append([float(sc[best_k]), margin, s_sc, float(feats[best_k][1]), float(feats[best_k][2]), miss_cap, miss_num, float(feats[best_k][10]), float(feats[best_k][12]), float(feats[best_k][13])])
                top_preds.append(txt)
            meta_y.append(is_imp)

        meta_X = np.array(meta_X, dtype=np.float32)
        meta_y = np.array(meta_y, dtype=np.int32)
        null_scaler = StandardScaler().fit(meta_X[:7500])
        null_clf = ExtraTreesClassifier(n_estimators=120, max_depth=10, min_samples_leaf=5, n_jobs=8, random_state=42).fit(meta_X[:7500], meta_y[:7500])
        null_ridge = RidgeClassifier(alpha=10.0, solver='lsqr').fit(null_scaler.transform(meta_X[:7500]), meta_y[:7500])

        p_et = null_clf.predict_proba(meta_X[7500:])[:, 1]
        r_dec = null_ridge.decision_function(null_scaler.transform(meta_X[7500:]))
        p_r = 1.0 / (1.0 + np.exp(-np.clip(r_dec, -10, 10)))
        probs_dev = 0.75 * p_et + 0.25 * p_r
        best_f1 = -1.0
        for th in np.linspace(0.25, 0.75, 21):
            f1s = []
            for p_imp, pred_txt, idx_i in zip(probs_dev, top_preds[7500:], all_idx[7500:]):
                p = '' if p_imp >= th else pred_txt
                f1s.append(metric_max_over_ground_truths(f1_score_squad, p, train_items[idx_i][2]))
            m = float(np.mean(f1s))
            if m > best_f1:
                best_f1 = m
                null_thresh = float(th)
        null_scaler = StandardScaler().fit(meta_X)
        null_clf.fit(meta_X, meta_y)
        null_ridge.fit(null_scaler.transform(meta_X), meta_y)

    ev_in = [(c, q, gts, False) for c, q, gts in eval_items]
    with Pool(8, initializer=_init_worker, initargs=(idf_map, def_idf)) as pool:
        ev_cands = pool.map(extract_candidates_for_item, ev_in, chunksize=100)

    f1_list, em_list = [], []
    for (cands, feats, _), (_, _, gts) in zip(ev_cands, eval_items):
        if len(feats) == 0:
            pred = ''
        else:
            sc = predict_span_scores(feats)
            best_k = int(np.argmax(sc))
            pred, s_sc, miss_cap, miss_num = cands[best_k]
            if has_null and null_clf is not None:
                sc_sorted = np.sort(sc)
                margin = float(sc_sorted[-1] - sc_sorted[-2]) if len(sc_sorted) > 1 else 0.0
                mx = np.array([[float(sc[best_k]), margin, s_sc, float(feats[best_k][1]), float(feats[best_k][2]), miss_cap, miss_num, float(feats[best_k][10]), float(feats[best_k][12]), float(feats[best_k][13])]], dtype=np.float32)
                p_et = null_clf.predict_proba(mx)[0, 1]
                r_dec = null_ridge.decision_function(null_scaler.transform(mx))[0]
                p_r = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, r_dec))))
                if 0.75 * p_et + 0.25 * p_r >= null_thresh:
                    pred = ''
        f1_list.append(metric_max_over_ground_truths(f1_score_squad, pred, gts))
        em_list.append(metric_max_over_ground_truths(exact_match_score, pred, gts))

    f1 = float(np.mean(f1_list) * 100.0)
    em = float(np.mean(em_list) * 100.0)
    elapsed = time.time() - t0

    res = {
        'iteration': 3,
        'category': 'extractive_qa',
        'dataset': dataset,
        'method': 'BM25 + char-3gram soft match + boundary-aware ExtraTrees/RF/Ridge span ranker' + (' + ET/Ridge null classifier' if has_null else ''),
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
    print(f'[iter3][extractive_qa/{dataset}] f1={f1:.3f}, em={em:.3f} ({elapsed:.2f}s)', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
