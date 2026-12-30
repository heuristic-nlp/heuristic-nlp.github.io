import re
import sys
import time
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, "/path/to/heuristic-nlp/Helium_medium")

from common import BENCHMARK_ROOT, load_jsonl, save_result

TOK_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(s):
    return TOK_RE.findall(s.lower())


def pair_features(s1_list, s2_list, vec):
    M1 = vec.transform(s1_list)
    M2 = vec.transform(s2_list)
    cos = np.asarray(M1.multiply(M2).sum(axis=1)).ravel()
    feats = np.zeros((len(s1_list), 7), dtype=np.float64)
    feats[:, 0] = cos
    for i, (a, b) in enumerate(zip(s1_list, s2_list)):
        ta = tokenize(a)
        tb = tokenize(b)
        sa = set(ta)
        sb = set(tb)
        inter = len(sa & sb)
        union = len(sa | sb)
        feats[i, 1] = inter / union if union else 0.0
        feats[i, 2] = inter / len(sa) if sa else 0.0
        feats[i, 3] = inter / len(sb) if sb else 0.0
        feats[i, 4] = abs(len(ta) - len(tb)) / max(len(ta), len(tb), 1)
        feats[i, 5] = len(ta) / max(len(tb), 1) if tb else 0.0
        feats[i, 6] = len(sa) / max(len(ta), 1) if ta else 0.0
    return feats


def run_snli():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "snli"
    tr = [r for r in load_jsonl(ds_dir / "train.jsonl") if int(r["label"]) != -1]
    ev = [r for r in load_jsonl(ds_dir / "test.jsonl") if int(r["label"]) != -1]
    s1_tr, s2_tr = [r["premise"] for r in tr], [r["hypothesis"] for r in tr]
    y_tr = np.array([int(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["premise"] for r in ev], [r["hypothesis"] for r in ev]
    y_ev = np.array([int(r["label"]) for r in ev])

    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=100000)
    vec.fit(s1_tr + s2_tr)
    X_tr = pair_features(s1_tr, s2_tr, vec)
    X_ev = pair_features(s1_ev, s2_ev, vec)

    clf = RidgeClassifier(alpha=1.0, solver="lsqr")
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_ev)
    acc = accuracy_score(y_ev, preds) * 100.0
    save_result(1, "sentence_pair", "snli", "Lexical overlap + TF-IDF cosine + RidgeClassifier(lsqr)", "test", len(tr), len(ev), {"accuracy": acc}, time.time() - t0)


def run_mrpc():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "mrpc"
    tr = load_jsonl(ds_dir / "train.jsonl")
    ev = load_jsonl(ds_dir / "test.jsonl")
    s1_tr, s2_tr = [r["sentence1"] for r in tr], [r["sentence2"] for r in tr]
    y_tr = np.array([int(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["sentence1"] for r in ev], [r["sentence2"] for r in ev]
    y_ev = np.array([int(r["label"]) for r in ev])

    vec = TfidfVectorizer(min_df=1, sublinear_tf=True)
    vec.fit(s1_tr + s2_tr)
    X_tr = pair_features(s1_tr, s2_tr, vec)
    X_ev = pair_features(s1_ev, s2_ev, vec)

    clf = RidgeClassifier(alpha=1.0, solver="lsqr")
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_ev)
    acc = accuracy_score(y_ev, preds) * 100.0
    f1 = f1_score(y_ev, preds) * 100.0
    save_result(1, "sentence_pair", "mrpc", "Lexical overlap + TF-IDF cosine + RidgeClassifier(lsqr)", "test", len(tr), len(ev), {"accuracy": acc, "f1": f1}, time.time() - t0)


def run_stsb():
    t0 = time.time()
    ds_dir = BENCHMARK_ROOT / "sentence_pair" / "stsb"
    tr = load_jsonl(ds_dir / "train.jsonl")
    ev = load_jsonl(ds_dir / "validation.jsonl")
    s1_tr, s2_tr = [r["sentence1"] for r in tr], [r["sentence2"] for r in tr]
    y_tr = np.array([float(r["label"]) for r in tr])
    s1_ev, s2_ev = [r["sentence1"] for r in ev], [r["sentence2"] for r in ev]
    y_ev = np.array([float(r["label"]) for r in ev])

    vec = TfidfVectorizer(min_df=1, sublinear_tf=True)
    vec.fit(s1_tr + s2_tr)
    X_tr = pair_features(s1_tr, s2_tr, vec)
    X_ev = pair_features(s1_ev, s2_ev, vec)

    reg = Ridge(alpha=1.0, solver="lsqr")
    reg.fit(X_tr, y_tr)
    preds = np.clip(reg.predict(X_ev), 0.0, 5.0)
    p = pearsonr(y_ev, preds).statistic * 100.0
    s = spearmanr(y_ev, preds).statistic * 100.0
    save_result(1, "sentence_pair", "stsb", "Lexical overlap + TF-IDF cosine + Ridge(lsqr)", "validation", len(tr), len(ev), {"avg_corr": 0.5 * (p + s), "pearson": p, "spearman": s}, time.time() - t0)


def main():
    run_snli()
    run_mrpc()
    run_stsb()


if __name__ == "__main__":
    main()
