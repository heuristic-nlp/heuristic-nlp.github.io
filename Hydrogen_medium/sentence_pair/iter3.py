import argparse
import difflib
import json
import math
import os
import re
import time
from collections import Counter
import numpy as np
from scipy.sparse import hstack, csr_matrix
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, Ridge
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit, KFold
from sklearn.preprocessing import StandardScaler, normalize

BENCHMARK_ROOT = '/path/to/heuristic-nlp/benchmark'
RESULTS_DIR = '/path/to/heuristic-nlp/Hydrogen_medium/results/iter3'

DATASETS = {
    'snli': ('train.jsonl', 'test.jsonl', 'test', 'premise', 'hypothesis', 'cls'),
    'mrpc': ('train.jsonl', 'test.jsonl', 'test', 'sentence1', 'sentence2', 'bin'),
    'stsb': ('train.jsonl', 'validation.jsonl', 'validation', 'sentence1', 'sentence2', 'reg'),
}

TOKEN_RE = re.compile(r'\w+|[^\w\s]')
NEG_WORDS = {'no', 'not', 'never', 'none', 'nothing', 'nowhere', 'neither', 'nor', 'nobody', "n't", 'cannot', 'without'}
STOPWORDS = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'of', 'to', 'and', 'or', 'for', 'with', 'by', 'as', 'that', 'this', 'it'}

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

def token_lcs_len(a, b):
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            curr[j + 1] = prev[j] + 1 if x == y else (curr[j] if curr[j] >= prev[j + 1] else prev[j + 1])
        prev = curr
    return prev[-1]

def char_3grams(w):
    return {w} if len(w) <= 3 else {w[i:i+3] for i in range(len(w) - 2)}

def pair_dense_features(s1s, s2s, idf_map, default_idf, include_slow=True):
    feats = np.zeros((len(s1s), 24), dtype=np.float64)
    for i, (s1, s2) in enumerate(zip(s1s, s2s)):
        t1 = tokenize(s1)
        t2 = tokenize(s2)
        c1 = [w for w in t1 if w not in STOPWORDS and w.isalnum()]
        c2 = [w for w in t2 if w not in STOPWORDS and w.isalnum()]
        set1, set2 = set(t1), set(t2)
        cset1, cset2 = set(c1), set(c2)
        inter = set1 & set2
        c_inter = cset1 & cset2
        l1, l2 = max(1, len(t1)), max(1, len(t2))

        jacc1 = len(inter) / max(1, len(set1 | set2))
        dice1 = 2.0 * len(inter) / max(1, len(set1) + len(set2))
        cov1 = len(inter) / max(1, len(set1))
        cov2 = len(inter) / max(1, len(set2))
        ccov1 = len(c_inter) / max(1, len(cset1))
        ccov2 = len(c_inter) / max(1, len(cset2))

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

        unmatched2 = [w for w in cset2 if w not in cset1]
        if unmatched2 and cset1:
            g1_list = [char_3grams(w) for w in cset1]
            soft_scores = []
            for w2 in unmatched2[:12]:
                g2 = char_3grams(w2)
                soft_scores.append(max(len(g2 & g1) / max(1, len(g2 | g1)) for g1 in g1_list))
            soft_mean = sum(soft_scores) / len(soft_scores)
            soft_min = min(soft_scores)
        else:
            soft_mean = 1.0 if not unmatched2 else 0.0
            soft_min = 1.0 if not unmatched2 else 0.0

        if include_slow:
            lcs = token_lcs_len(t1[:60], t2[:60])
            lcs_r = 2.0 * lcs / (l1 + l2)
            char_sim = difflib.SequenceMatcher(None, s1.lower()[:200], s2.lower()[:200]).quick_ratio()
        else:
            lcs_r = dice1
            char_sim = dice1

        neg1 = sum(1 for w in t1 if w in NEG_WORDS)
        neg2 = sum(1 for w in t2 if w in NEG_WORDS)
        nums1 = {w for w in t1 if any(c.isdigit() for c in w)}
        nums2 = {w for w in t2 if any(c.isdigit() for c in w)}
        num_mismatch = 1.0 if (nums1 != nums2 and (nums1 or nums2)) else 0.0
        num_match = 1.0 if (nums1 and nums1 == nums2) else 0.0

        feats[i] = [
            jacc1, dice1, cov1, cov2, ccov1, ccov2,
            b_jacc, b_cov2,
            idf_jacc, idf_cov1, idf_cov2,
            soft_mean, soft_min, lcs_r, char_sim,
            len(t1) - len(t2), abs(len(t1) - len(t2)), min(l1, l2) / max(l1, l2),
            neg1, neg2, abs(neg1 - neg2), num_mismatch, num_match,
            len(unmatched2) / max(1, len(cset2)),
        ]
    return feats

def build_cross_word_features(s1s, s2s, n_features=2**17):
    def gen():
        for s1, s2 in zip(s1s, s2s):
            c1 = [w for w in tokenize(s1) if w not in STOPWORDS and w.isalnum()][:18]
            c2 = [w for w in tokenize(s2) if w not in STOPWORDS and w.isalnum()][:18]
            s1_set, s2_set = set(c1), set(c2)
            d = {}
            for w in s2_set - s1_set:
                d['H_ONLY_' + w] = 1.0
            for w in s1_set - s2_set:
                d['P_ONLY_' + w] = 1.0
            for w1 in c1[:12]:
                for w2 in c2[:12]:
                    if w1 != w2:
                        d[w1 + '>>' + w2] = 1.0
            yield d
    return FeatureHasher(n_features=n_features, input_type='dict').transform(gen())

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

    is_large = len(tr1) > 100000
    d_tr = pair_dense_features(tr1, tr2, idf_map, default_idf, include_slow=not is_large)
    d_ev = pair_dense_features(ev1, ev2, idf_map, default_idf, include_slow=not is_large)

    w_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100000)
    c_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=80000)
    w_vec.fit(tr1 + tr2)
    c_vec.fit(tr1 + tr2)

    W1_tr, W2_tr = w_vec.transform(tr1), w_vec.transform(tr2)
    W1_ev, W2_ev = w_vec.transform(ev1), w_vec.transform(ev2)
    C1_tr, C2_tr = c_vec.transform(tr1), c_vec.transform(tr2)
    C1_ev, C2_ev = c_vec.transform(ev1), c_vec.transform(ev2)

    # LSA / TruncatedSVD (64-dim) purely from train TF-IDF
    svd = TruncatedSVD(n_components=64, random_state=42)
    svd.fit(W1_tr[:50000])
    L1_tr = normalize(svd.transform(W1_tr))
    L2_tr = normalize(svd.transform(W2_tr))
    L1_ev = normalize(svd.transform(W1_ev))
    L2_ev = normalize(svd.transform(W2_ev))

    lsa_cos_tr = (L1_tr * L2_tr).sum(axis=1, keepdims=True)
    lsa_l1_tr = np.abs(L1_tr - L2_tr).sum(axis=1, keepdims=True)
    lsa_l2_tr = np.linalg.norm(L1_tr - L2_tr, axis=1, keepdims=True)
    lsa_cos_ev = (L1_ev * L2_ev).sum(axis=1, keepdims=True)
    lsa_l1_ev = np.abs(L1_ev - L2_ev).sum(axis=1, keepdims=True)
    lsa_l2_ev = np.linalg.norm(L1_ev - L2_ev, axis=1, keepdims=True)

    wcos_tr = np.asarray(W1_tr.multiply(W2_tr).sum(axis=1)).ravel()[:, None]
    wcos_ev = np.asarray(W1_ev.multiply(W2_ev).sum(axis=1)).ravel()[:, None]
    ccos_tr = np.asarray(C1_tr.multiply(C2_tr).sum(axis=1)).ravel()[:, None]
    ccos_ev = np.asarray(C1_ev.multiply(C2_ev).sum(axis=1)).ravel()[:, None]

    scaler = StandardScaler()
    dense_tr = scaler.fit_transform(np.hstack([d_tr, wcos_tr, ccos_tr, lsa_cos_tr, lsa_l1_tr, lsa_l2_tr]))
    dense_ev = scaler.transform(np.hstack([d_ev, wcos_ev, ccos_ev, lsa_cos_ev, lsa_l1_ev, lsa_l2_ev]))

    if dataset == 'snli':
        cross_tr = build_cross_word_features(tr1, tr2, n_features=2**17)
        cross_ev = build_cross_word_features(ev1, ev2, n_features=2**17)
        X_tr = hstack([csr_matrix(dense_tr), W1_tr, W2_tr, W1_tr.multiply(W2_tr), C1_tr.multiply(C2_tr), cross_tr]).tocsr()
        X_ev = hstack([csr_matrix(dense_ev), W1_ev, W2_ev, W1_ev.multiply(W2_ev), C1_ev.multiply(C2_ev), cross_ev]).tocsr()
    else:
        X_tr = hstack([csr_matrix(dense_tr), W1_tr, W2_tr, W1_tr.multiply(W2_tr), abs(W1_tr - W2_tr), C1_tr, C2_tr, C1_tr.multiply(C2_tr), abs(C1_tr - C2_tr)]).tocsr()
        X_ev = hstack([csr_matrix(dense_ev), W1_ev, W2_ev, W1_ev.multiply(W2_ev), abs(W1_ev - W2_ev), C1_ev, C2_ev, C1_ev.multiply(C2_ev), abs(C1_ev - C2_ev)]).tocsr()

    if task_type == 'reg':
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof_et = np.zeros(len(y_tr))
        oof_rf = np.zeros(len(y_tr))
        for tr_i, va_i in kf.split(dense_tr):
            et = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=3, n_jobs=8, random_state=42).fit(dense_tr[tr_i], y_tr[tr_i])
            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=8, random_state=42).fit(dense_tr[tr_i], y_tr[tr_i])
            oof_et[va_i] = et.predict(dense_tr[va_i])
            oof_rf[va_i] = rf.predict(dense_tr[va_i])

        best_alpha, best_w = 10.0, 0.4
        best_corr = -1.0
        oof_tree = 0.6 * oof_et + 0.4 * oof_rf
        for alpha in [5.0, 15.0, 30.0]:
            oof_r = np.zeros(len(y_tr))
            for tr_i, va_i in kf.split(X_tr):
                m = Ridge(alpha=alpha, solver='lsqr', tol=1e-3).fit(X_tr[tr_i], y_tr[tr_i])
                oof_r[va_i] = m.predict(X_tr[va_i])
            for w in [0.0, 0.2, 0.4, 0.6, 0.8]:
                pred = np.clip(w * oof_r + (1 - w) * oof_tree, 0.0, 5.0)
                c = (pearsonr(y_tr, pred).statistic + spearmanr(y_tr, pred).statistic) / 2.0
                if c > best_corr:
                    best_corr = c
                    best_alpha, best_w = alpha, w
        m_full = Ridge(alpha=best_alpha, solver='lsqr', tol=1e-3).fit(X_tr, y_tr)
        et_full = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=8, random_state=42).fit(dense_tr, y_tr)
        rf_full = RandomForestRegressor(n_estimators=250, min_samples_leaf=3, n_jobs=8, random_state=42).fit(dense_tr, y_tr)
        tree_ev = 0.6 * et_full.predict(dense_ev) + 0.4 * rf_full.predict(dense_ev)
        preds = np.clip(best_w * m_full.predict(X_ev) + (1 - best_w) * tree_ev, 0.0, 5.0)
        p = float(pearsonr(y_ev, preds).statistic * 100.0)
        s = float(spearmanr(y_ev, preds).statistic * 100.0)
        metrics = {'avg_corr': round((p + s) / 2.0, 5), 'pearson': round(p, 5), 'spearman': round(s, 5)}
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        tr_i, dev_i = next(sss.split(np.zeros(len(y_tr)), y_tr))
        tr_tune_i = np.random.RandomState(42).choice(tr_i, size=30000, replace=False) if len(tr_i) > 30000 else tr_i
        et = ExtraTreesClassifier(n_estimators=200 if not is_large else 100, min_samples_leaf=3, n_jobs=8, random_state=42)
        et.fit(dense_tr[tr_tune_i], y_tr[tr_tune_i])
        et_dev = et.predict_proba(dense_tr[dev_i])
        et_norm = (et_dev - et_dev.mean(axis=1, keepdims=True)) / (et_dev.std(axis=1, keepdims=True) + 1e-8)

        best_cfg = (0.5, 2.0, 0.45, 0.35, 0.2)
        best_acc = -1.0
        for c_svc, alpha in [(0.25, 2.0), (0.5, 1.5), (1.0, 1.0)]:
            svc = LinearSVC(C=c_svc, dual=True, max_iter=1500, random_state=42).fit(X_tr[tr_tune_i], y_tr[tr_tune_i])
            rid = RidgeClassifier(alpha=alpha, solver='lsqr', tol=1e-3, max_iter=150).fit(X_tr[tr_tune_i], y_tr[tr_tune_i])
            s1 = svc.decision_function(X_tr[dev_i])
            s2 = rid.decision_function(X_tr[dev_i])
            if s1.ndim == 1:
                s1 = np.column_stack([-s1, s1])
                s2 = np.column_stack([-s2, s2])
            s1 = (s1 - s1.mean(axis=1, keepdims=True)) / (s1.std(axis=1, keepdims=True) + 1e-8)
            s2 = (s2 - s2.mean(axis=1, keepdims=True)) / (s2.std(axis=1, keepdims=True) + 1e-8)
            for w1, w2, w3 in [(0.6, 0.4, 0.0), (0.5, 0.5, 0.0), (0.5, 0.3, 0.2), (0.4, 0.4, 0.2), (0.3, 0.5, 0.2)]:
                acc_d = accuracy_score(y_tr[dev_i], np.argmax(w1 * s1 + w2 * s2 + w3 * et_norm, axis=1))
                if acc_d > best_acc:
                    best_acc = acc_d
                    best_cfg = (c_svc, alpha, w1, w2, w3)

        c_opt, a_opt, w1, w2, w3 = best_cfg
        svc_f = LinearSVC(C=c_opt, dual=True, max_iter=1500, random_state=42).fit(X_tr, y_tr)
        rid_f = RidgeClassifier(alpha=a_opt, solver='lsqr', tol=1e-3, max_iter=180).fit(X_tr, y_tr)
        et_f = ExtraTreesClassifier(n_estimators=250 if not is_large else 100, min_samples_leaf=3, n_jobs=8, random_state=42).fit(dense_tr, y_tr)
        s1_ev = svc_f.decision_function(X_ev)
        s2_ev = rid_f.decision_function(X_ev)
        if s1_ev.ndim == 1:
            s1_ev = np.column_stack([-s1_ev, s1_ev])
            s2_ev = np.column_stack([-s2_ev, s2_ev])
        s1_ev = (s1_ev - s1_ev.mean(axis=1, keepdims=True)) / (s1_ev.std(axis=1, keepdims=True) + 1e-8)
        s2_ev = (s2_ev - s2_ev.mean(axis=1, keepdims=True)) / (s2_ev.std(axis=1, keepdims=True) + 1e-8)
        et_ev = et_f.predict_proba(dense_ev)
        et_ev = (et_ev - et_ev.mean(axis=1, keepdims=True)) / (et_ev.std(axis=1, keepdims=True) + 1e-8)
        preds = np.argmax(w1 * s1_ev + w2 * s2_ev + w3 * et_ev, axis=1)
        acc = float(accuracy_score(y_ev, preds) * 100.0)
        metrics = {'accuracy': round(acc, 5)}
        if task_type == 'bin':
            metrics['f1'] = round(float(f1_score(y_ev, preds) * 100.0), 5)

    elapsed = time.time() - t0
    res = {
        'iteration': 3,
        'category': 'sentence_pair',
        'dataset': dataset,
        'method': 'LSA(64) + Soft-alignment + LCS + Word/CharWB TF-IDF + Cross-pairs + LinearSVC/Ridge/ExtraTrees ensemble',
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
    print(f'[iter3][sentence_pair/{dataset}] {metrics} ({elapsed:.2f}s)', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='all', choices=list(DATASETS.keys()) + ['all'])
    args = parser.parse_args()
    targets = list(DATASETS.keys()) if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        run_dataset(ds)
