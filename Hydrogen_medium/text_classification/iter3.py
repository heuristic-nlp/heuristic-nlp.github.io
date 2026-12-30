import argparse
import json
import os
import re
import time
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter3'

DATASETS = {
    'ag_news': ('train.jsonl', 'test.jsonl', 'test', 'text'),
    'imdb': ('train.jsonl', 'test.jsonl', 'test', 'text'),
    'sst2': ('train.jsonl', 'validation.jsonl', 'validation', 'sentence'),
}

NEG_TRIGGERS = {'not', 'never', 'no', 'neither', 'nor', 'nobody', 'nothing', 'nowhere', "n't", 'cannot', "can't", "won't", "don't", "didn't", "doesn't", "isn't", "aren't", "wasn't", "weren't"}
PUNCT_BREAK = {'.', ',', '!', '?', ';', ':', '(', ')'}
NEG_TOKEN_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]")

def add_negation_tags(text):
    toks = NEG_TOKEN_RE.findall(text)
    out = []
    neg = False
    for t in toks:
        tl = t.lower()
        if tl in PUNCT_BREAK:
            neg = False
            out.append(t)
        elif tl in NEG_TRIGGERS or tl.endswith("n't"):
            neg = True
            out.append(t)
        elif neg and any(c.isalnum() for c in t):
            out.append('NEG_' + tl)
            out.append(t)
        else:
            out.append(t)
    return ' '.join(out)

def load_jsonl(path, text_key):
    texts, labels = [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            texts.append(row[text_key])
            labels.append(int(row['label']))
    return texts, np.array(labels, dtype=np.int32)

def compute_nb_ratios(X_cnt, y, classes, alpha=1.0):
    ratios = {}
    total_counts = np.asarray(X_cnt.sum(axis=0)).ravel()
    for c in classes:
        mask = (y == c)
        p = np.asarray(X_cnt[mask].sum(axis=0)).ravel() + alpha
        q = (total_counts - np.asarray(X_cnt[mask].sum(axis=0)).ravel()) + alpha
        ratios[c] = np.log((p / p.sum()) / (q / q.sum()))
    return ratios

def norm_scores(S):
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True) + 1e-8
    return (S - mu) / sd

def fit_predict_scores(X_tr, X_cnt_tr, y_tr, X_ev, classes, c_svc=0.5, alpha_ridge=1.0):
    # 1. LinearSVC (LIBLINEAR dual coordinate descent)
    svc = LinearSVC(C=c_svc, dual=True, max_iter=2000, random_state=42)
    svc.fit(X_tr, y_tr)
    s1 = svc.decision_function(X_ev)
    if s1.ndim == 1:
        s1 = np.column_stack([-s1, s1])

    # 2. NB-SVM (Wang & Manning 2012)
    ratios = compute_nb_ratios(X_cnt_tr, y_tr, classes, alpha=1.0)
    if len(classes) == 2:
        r = ratios[classes[1]]
        nbsvm = LinearSVC(C=c_svc, dual=True, max_iter=2000, random_state=42)
        nbsvm.fit(X_tr.multiply(r), y_tr)
        s2_1d = nbsvm.decision_function(X_ev.multiply(r))
        s2 = np.column_stack([-s2_1d, s2_1d])
    else:
        s2_cols = []
        for c in classes:
            r = ratios[c]
            y_bin = (y_tr == c).astype(np.int32)
            clf_c = LinearSVC(C=c_svc, dual=True, max_iter=2000, random_state=42)
            clf_c.fit(X_tr.multiply(r), y_bin)
            s2_cols.append(clf_c.decision_function(X_ev.multiply(r)))
        s2 = np.column_stack(s2_cols)

    # 3. RidgeClassifier (closed-form / lsqr)
    ridge = RidgeClassifier(alpha=alpha_ridge, solver='lsqr', tol=1e-2, max_iter=80)
    ridge.fit(X_tr, y_tr)
    s3 = ridge.decision_function(X_ev)
    if s3.ndim == 1:
        s3 = np.column_stack([-s3, s3])

    # 4. ComplementNB
    cnb = ComplementNB(alpha=0.2)
    cnb.fit(X_tr, y_tr)
    s4 = cnb.predict_log_proba(X_ev)

    return norm_scores(s1), norm_scores(s2), norm_scores(s3), norm_scores(s4)

def run_dataset(dataset):
    train_file, eval_file, eval_split, text_key = DATASETS[dataset]
    d_dir = os.path.join(BENCHMARK_ROOT, 'text_classification', dataset)
    t0 = time.time()
    train_texts, y_train = load_jsonl(os.path.join(d_dir, train_file), text_key)
    eval_texts, y_eval = load_jsonl(os.path.join(d_dir, eval_file), text_key)

    if dataset in ('imdb', 'sst2'):
        tr_proc = [add_negation_tags(t) for t in train_texts]
        ev_proc = [add_negation_tags(t) for t in eval_texts]
    else:
        tr_proc, ev_proc = train_texts, eval_texts

    w_vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=120000)
    c_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=100000)

    X_tr = hstack([w_vec.fit_transform(tr_proc), c_vec.fit_transform(train_texts)]).tocsr()
    X_ev = hstack([w_vec.transform(ev_proc), c_vec.transform(eval_texts)]).tocsr()
    X_cnt_tr = (X_tr > 0).astype(np.float64)
    classes = np.unique(y_train)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, dev_idx = next(sss.split(np.zeros(len(y_train)), y_train))
    if len(tr_idx) > 30000:
        rng = np.random.RandomState(42)
        tr_tune_idx = rng.choice(tr_idx, size=30000, replace=False)
    else:
        tr_tune_idx = tr_idx

    best_cfg = (0.5, 1.0, 0.35, 0.35, 0.2, 0.1)
    best_dev_acc = -1.0
    for c_svc, a_r in [(0.25, 1.5), (0.5, 1.0), (1.0, 0.75)]:
        s1, s2, s3, s4 = fit_predict_scores(
            X_tr[tr_tune_idx], X_cnt_tr[tr_tune_idx], y_train[tr_tune_idx],
            X_tr[dev_idx], classes, c_svc=c_svc, alpha_ridge=a_r
        )
        for w1, w2, w3, w4 in [
            (0.4, 0.4, 0.2, 0.0),
            (0.35, 0.35, 0.2, 0.1),
            (0.3, 0.5, 0.15, 0.05),
            (0.5, 0.3, 0.15, 0.05),
            (0.25, 0.25, 0.4, 0.1),
        ]:
            comb = w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4
            acc_dev = accuracy_score(y_train[dev_idx], classes[np.argmax(comb, axis=1)])
            if acc_dev > best_dev_acc:
                best_dev_acc = acc_dev
                best_cfg = (c_svc, a_r, w1, w2, w3, w4)

    c_opt, a_opt, w1, w2, w3, w4 = best_cfg
    s1_ev, s2_ev, s3_ev, s4_ev = fit_predict_scores(
        X_tr, X_cnt_tr, y_train, X_ev, classes, c_svc=c_opt, alpha_ridge=a_opt
    )
    preds = classes[np.argmax(w1 * s1_ev + w2 * s2_ev + w3 * s3_ev + w4 * s4_ev, axis=1)]

    acc = float(accuracy_score(y_eval, preds) * 100.0)
    elapsed = time.time() - t0

    res = {
        'iteration': 3,
        'category': 'text_classification',
        'dataset': dataset,
        'method': f'Negation-tagged Word(1-3)+CharWB(2-5) TF-IDF + LinearSVC + NB-SVM + Ridge + ComplementNB ensemble (C={c_opt})',
        'eval_split': eval_split,
        'num_train': len(train_texts),
        'num_eval': len(eval_texts),
        'metrics': {'accuracy': round(acc, 5)},
        'elapsed_sec': round(elapsed, 2),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f'text_classification__{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f'[iter3][text_classification/{dataset}] acc={acc:.3f} (dev={best_dev_acc*100:.2f}, cfg={best_cfg}, {elapsed:.2f}s)', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
