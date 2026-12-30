import argparse
import json
import math
import os
import re
import time
from collections import Counter
import numpy as np
from scipy.sparse import hstack, csr_matrix
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter1'

DATASETS = {
    'snli': ('train.jsonl', 'test.jsonl', 'test', 'premise', 'hypothesis', 'cls'),
    'mrpc': ('train.jsonl', 'test.jsonl', 'test', 'sentence1', 'sentence2', 'bin'),
    'stsb': ('train.jsonl', 'validation.jsonl', 'validation', 'sentence1', 'sentence2', 'reg'),
}

TOKEN_RE = re.compile(r'\w+|[^\w\s]')
NEG_WORDS = {'no', 'not', 'never', 'none', 'nothing', 'nowhere', 'neither', 'nor', 'nobody', "n't", 'cannot', 'without'}

def tokenize(s):
    return TOKEN_RE.findall(s.lower())

def load_pairs(path, k1, k2, task_type):
    s1s, s2s, ys = [], [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            lbl = row['label']
            if lbl == -1:
                continue
            s1s.append(row[k1])
            s2s.append(row[k2])
            ys.append(float(lbl) if task_type == 'reg' else int(lbl))
    dtype = np.float64 if task_type == 'reg' else np.int32
    return s1s, s2s, np.array(ys, dtype=dtype)

def pair_dense_features(s1s, s2s, idf_map, default_idf):
    feats = np.zeros((len(s1s), 16), dtype=np.float64)
    for i, (s1, s2) in enumerate(zip(s1s, s2s)):
        t1 = tokenize(s1)
        t2 = tokenize(s2)
        set1, set2 = set(t1), set(t2)
        inter = set1 & set2
        union = set1 | set2
        l1, l2 = max(1, len(t1)), max(1, len(t2))

        jacc1 = len(inter) / max(1, len(union))
        dice1 = 2.0 * len(inter) / max(1, len(set1) + len(set2))
        cov1 = len(inter) / max(1, len(set1))
        cov2 = len(inter) / max(1, len(set2))

        b1 = set(zip(t1, t1[1:]))
        b2 = set(zip(t2, t2[1:]))
        b_inter = b1 & b2
        b_jacc = len(b_inter) / max(1, len(b1 | b2))
        b_cov2 = len(b_inter) / max(1, len(b2))

        idf_inter = sum(idf_map.get(w, default_idf) for w in inter)
        idf_1 = sum(idf_map.get(w, default_idf) for w in set1)
        idf_2 = sum(idf_map.get(w, default_idf) for w in set2)
        idf_cov1 = idf_inter / max(1e-9, idf_1)
        idf_cov2 = idf_inter / max(1e-9, idf_2)
        idf_jacc = idf_inter / max(1e-9, idf_1 + idf_2 - idf_inter)

        neg1 = sum(1 for w in t1 if w in NEG_WORDS)
        neg2 = sum(1 for w in t2 if w in NEG_WORDS)
        nums1 = {w for w in t1 if any(c.isdigit() for c in w)}
        nums2 = {w for w in t2 if any(c.isdigit() for c in w)}
        num_mismatch = 1.0 if (nums1 != nums2 and (nums1 or nums2)) else 0.0

        feats[i] = [
            jacc1, dice1, cov1, cov2,
            b_jacc, b_cov2,
            idf_jacc, idf_cov1, idf_cov2,
            len(t1) - len(t2), abs(len(t1) - len(t2)), min(l1, l2) / max(l1, l2),
            neg1, neg2, abs(neg1 - neg2), num_mismatch
        ]
    return feats

def run_dataset(dataset):
    train_file, eval_file, eval_split, k1, k2, task_type = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'sentence_pair', dataset)
    t0 = time.time()
    tr1, tr2, y_tr = load_pairs(os.path.join(d_dir, train_file), k1, k2, task_type)
    ev1, ev2, y_ev = load_pairs(os.path.join(d_dir, eval_file), k1, k2, task_type)

    df = Counter()
    for s in tr1 + tr2:
        for w in set(tokenize(s)):
            df[w] += 1
    N = 2 * len(tr1)
    idf_map = {w: math.log((N + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    default_idf = math.log(N + 1.0) + 1.0

    d_tr = pair_dense_features(tr1, tr2, idf_map, default_idf)
    d_ev = pair_dense_features(ev1, ev2, idf_map, default_idf)

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100000)
    vec.fit(tr1 + tr2)
    X1_tr = vec.transform(tr1)
    X2_tr = vec.transform(tr2)
    X1_ev = vec.transform(ev1)
    X2_ev = vec.transform(ev2)

    cos_tr = np.asarray(X1_tr.multiply(X2_tr).sum(axis=1)).ravel()[:, None]
    cos_ev = np.asarray(X1_ev.multiply(X2_ev).sum(axis=1)).ravel()[:, None]

    scaler = StandardScaler()
    dense_tr = scaler.fit_transform(np.hstack([d_tr, cos_tr]))
    dense_ev = scaler.transform(np.hstack([d_ev, cos_ev]))

    X_tr = hstack([csr_matrix(dense_tr), X1_tr, X2_tr, X1_tr.multiply(X2_tr)]).tocsr()
    X_ev = hstack([csr_matrix(dense_ev), X1_ev, X2_ev, X1_ev.multiply(X2_ev)]).tocsr()

    if task_type == 'reg':
        model = Ridge(alpha=5.0, solver='lsqr')
        model.fit(X_tr, y_tr)
        preds = np.clip(model.predict(X_ev), 0.0, 5.0)
        p = float(pearsonr(y_ev, preds).statistic * 100.0)
        s = float(spearmanr(y_ev, preds).statistic * 100.0)
        metrics = {
            'avg_corr': round((p + s) / 2.0, 5),
            'pearson': round(p, 5),
            'spearman': round(s, 5),
        }
    else:
        model = RidgeClassifier(alpha=2.0, solver='lsqr')
        model.fit(X_tr, y_tr)
        preds = model.predict(X_ev)
        acc = float(accuracy_score(y_ev, preds) * 100.0)
        metrics = {'accuracy': round(acc, 5)}
        if task_type == 'bin':
            metrics['f1'] = round(float(f1_score(y_ev, preds) * 100.0), 5)

    elapsed = time.time() - t0
    res = {
        'iteration': 1,
        'category': 'sentence_pair',
        'dataset': dataset,
        'method': 'Lexical/IDF overlap + TF-IDF cosine/hadamard + Ridge(lsqr)',
        'eval_split': eval_split,
        'num_train': len(tr1),
        'num_eval': len(ev1),
        'metrics': metrics,
        'elapsed_sec': round(elapsed, 2),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f'sentence_pair__{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f'[iter1][sentence_pair/{dataset}] {metrics} ({elapsed:.2f}s)')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
