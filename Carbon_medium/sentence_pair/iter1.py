import os
import re
import sys
import time
import numpy as np
from scipy import linalg
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common

_WORD_RE = re.compile(r"\w+")


def tokenize(s):
    return _WORD_RE.findall(s.lower())


def levenshtein_norm(a, b):
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb] / max(la, lb)


def extract_pair_features(s1_list, s2_list, vec):
    tf1 = vec.transform(s1_list)
    tf2 = vec.transform(s2_list)
    cos = np.asarray(tf1.multiply(tf2).sum(axis=1)).ravel()
    l1_diff = np.asarray(np.abs(tf1 - tf2).sum(axis=1)).ravel()

    feats = np.zeros((len(s1_list), 12), dtype=np.float64)
    feats[:, 0] = cos
    feats[:, 1] = l1_diff
    for idx, (s1, s2) in enumerate(zip(s1_list, s2_list)):
        t1 = tokenize(s1)
        t2 = tokenize(s2)
        set1, set2 = set(t1), set(t2)
        inter = len(set1 & set2)
        union = max(1, len(set1 | set2))
        jacc1 = inter / union
        cont1 = inter / max(1, len(set1))
        cont2 = inter / max(1, len(set2))

        bg1 = set(zip(t1, t1[1:]))
        bg2 = set(zip(t2, t2[1:]))
        bg_jacc = len(bg1 & bg2) / max(1, len(bg1 | bg2)) if (bg1 or bg2) else 1.0

        len1, len2 = len(t1), len(t2)
        len_ratio = min(len1, len2) / max(1, max(len1, len2))
        len_diff = (len1 - len2) / max(1.0, 0.5 * (len1 + len2))
        c_ratio = min(len(s1), len(s2)) / max(1, max(len(s1), len(s2)))
        lev = levenshtein_norm(t1[:48], t2[:48])

        feats[idx, 2] = jacc1
        feats[idx, 3] = cont1
        feats[idx, 4] = cont2
        feats[idx, 5] = bg_jacc
        feats[idx, 6] = len_ratio
        feats[idx, 7] = len_diff
        feats[idx, 8] = abs(len_diff)
        feats[idx, 9] = c_ratio
        feats[idx, 10] = 1.0 - lev
        feats[idx, 11] = cos[idx] * jacc1
    return feats


def fit_closed_form_ridge(X, Y, alpha=1.0):
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    reg = alpha * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 1e-8
    A = Xb.T @ Xb + reg
    B = Xb.T @ Y
    W = linalg.solve(A, B, assume_a="pos")
    return W


def predict_ridge(X, W):
    Xb = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    return Xb @ W


def run_snli():
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "snli")
    tr_rows = [r for r in common.load_jsonl(os.path.join(dpath, "train.jsonl")) if r["label"] != -1]
    ev_rows = [r for r in common.load_jsonl(os.path.join(dpath, "test.jsonl")) if r["label"] != -1]

    s1_tr = [r["premise"] for r in tr_rows]
    s2_tr = [r["hypothesis"] for r in tr_rows]
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)

    s1_ev = [r["premise"] for r in ev_rows]
    s2_ev = [r["hypothesis"] for r in ev_rows]
    y_ev = np.array([int(r["label"]) for r in ev_rows], dtype=np.int64)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=80000, sublinear_tf=True)
    vec.fit(s1_tr + s2_tr)

    X_tr = extract_pair_features(s1_tr, s2_tr, vec)
    X_ev = extract_pair_features(s1_ev, s2_ev, vec)

    Y_oh = np.eye(3, dtype=np.float64)[y_tr]
    W = fit_closed_form_ridge(X_tr, Y_oh, alpha=10.0)
    preds = np.argmax(predict_ridge(X_ev, W), axis=1)

    metrics = common.eval_accuracy(y_ev, preds)
    common.save_result(
        iteration=1,
        category="sentence_pair",
        dataset="snli",
        method="TF-IDF Cosine + Lexical Overlap/Edit-Distance Features + Closed-Form Ridge Classifier",
        eval_split="test",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_mrpc():
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "mrpc")
    tr_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    ev_rows = common.load_jsonl(os.path.join(dpath, "test.jsonl"))

    s1_tr = [r["sentence1"] for r in tr_rows]
    s2_tr = [r["sentence2"] for r in tr_rows]
    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)

    s1_ev = [r["sentence1"] for r in ev_rows]
    s2_ev = [r["sentence2"] for r in ev_rows]
    y_ev = np.array([int(r["label"]) for r in ev_rows], dtype=np.int64)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    vec.fit(s1_tr + s2_tr)

    X_tr = extract_pair_features(s1_tr, s2_tr, vec)
    X_ev = extract_pair_features(s1_ev, s2_ev, vec)

    Y_oh = np.eye(2, dtype=np.float64)[y_tr]
    W = fit_closed_form_ridge(X_tr, Y_oh, alpha=1.0)
    preds = np.argmax(predict_ridge(X_ev, W), axis=1)

    metrics = common.eval_mrpc(y_ev, preds)
    common.save_result(
        iteration=1,
        category="sentence_pair",
        dataset="mrpc",
        method="TF-IDF Cosine + Lexical Overlap/Edit-Distance Features + Closed-Form Ridge Classifier",
        eval_split="test",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


def run_stsb():
    t0 = time.time()
    dpath = os.path.join(common.BENCHMARK_ROOT, "sentence_pair", "stsb")
    tr_rows = common.load_jsonl(os.path.join(dpath, "train.jsonl"))
    ev_rows = common.load_jsonl(os.path.join(dpath, "validation.jsonl"))

    s1_tr = [r["sentence1"] for r in tr_rows]
    s2_tr = [r["sentence2"] for r in tr_rows]
    y_tr = np.array([float(r["label"]) for r in tr_rows], dtype=np.float64)

    s1_ev = [r["sentence1"] for r in ev_rows]
    s2_ev = [r["sentence2"] for r in ev_rows]
    y_ev = np.array([float(r["label"]) for r in ev_rows], dtype=np.float64)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    vec.fit(s1_tr + s2_tr)

    X_tr = extract_pair_features(s1_tr, s2_tr, vec)
    X_ev = extract_pair_features(s1_ev, s2_ev, vec)

    W = fit_closed_form_ridge(X_tr, y_tr, alpha=1.0)
    preds = np.clip(predict_ridge(X_ev, W), 0.0, 5.0)

    metrics = common.eval_stsb(y_ev, preds)
    common.save_result(
        iteration=1,
        category="sentence_pair",
        dataset="stsb",
        method="TF-IDF Cosine + Lexical Overlap/Edit-Distance Features + Closed-Form Ridge Regression",
        eval_split="validation",
        num_train=len(tr_rows),
        num_eval=len(ev_rows),
        metrics=metrics,
        elapsed_sec=time.time() - t0,
    )


if __name__ == "__main__":
    run_snli()
    run_mrpc()
    run_stsb()
