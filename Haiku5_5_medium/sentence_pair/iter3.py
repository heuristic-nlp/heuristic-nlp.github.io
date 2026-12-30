"""Iteration 3 - sentence pairs: degree-2 feature expansion with closed-form ridge; hyperparameters and
thresholds selected on a 10% internal train dev split."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from common import MultinomialNB, load_split, run_datasets, split_dev
from iter1 import CAT, SPECS, best_threshold
from iter2 import snli_feats2, build_matrix

ALPHAS = [0.1, 0.25, 0.5, 1.0]
LAMS = [0.01, 0.1, 1.0, 10.0]


def poly2(M):
    d = M.shape[1]
    cols = [M]
    for i in range(d):
        for j in range(i, d):
            cols.append((M[:, i] * M[:, j])[:, None])
    return np.hstack(cols)


def fit_ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda M: ((M - mu) / sd) @ w + ym


def run_dataset(ds, split):
    full = load_split(CAT, ds, "train")
    ev = load_split(CAT, ds, split)
    if ds == "snli":
        full = [r for r in full if r["label"] != -1]
        ev = [r for r in ev if r["label"] != -1]
        tr, dev = split_dev(full, frac=0.1, seed=0)
        ytr = np.array([r["label"] for r in tr])
        ydev = np.array([r["label"] for r in dev])
        yev = np.array([r["label"] for r in ev])
        vec = CountVectorizer(analyzer=lambda d: d, binary=True, min_df=2)
        Xtr = vec.fit_transform([snli_feats2(r["premise"], r["hypothesis"]) for r in tr])
        Xdev = vec.transform([snli_feats2(r["premise"], r["hypothesis"]) for r in dev])
        best = None
        for a in ALPHAS:
            acc = accuracy_score(ydev, MultinomialNB(alpha=a).fit(Xtr, ytr, 3).predict(Xdev))
            if best is None or acc > best[0]:
                best = (acc, a)
        nb = MultinomialNB(alpha=best[1]).fit(Xtr, ytr, 3)
        Xev = vec.transform([snli_feats2(r["premise"], r["hypothesis"]) for r in ev])
        return {
            "method": (f"Hyp/premise word, bigram, novel/missing-word, negation features; NB alpha={best[1]} "
                       f"selected on 10% internal dev (acc={best[0]:.4f})"),
            "num_train": len(tr), "num_eval": len(ev),
            "metrics": {"accuracy": accuracy_score(yev, nb.predict(Xev))},
        }

    tr, dev = split_dev(full, frac=0.1, seed=0)
    tvec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    tvec.fit([r["sentence1"] for r in tr] + [r["sentence2"] for r in tr])
    Mtr = poly2(build_matrix(tr, tvec))
    Mdev = poly2(build_matrix(dev, tvec))
    Mev = poly2(build_matrix(ev, tvec))
    ytr = np.array([r["label"] for r in tr], dtype=float)
    ydev = np.array([r["label"] for r in dev], dtype=float)

    if ds == "mrpc":
        ydev_i = ydev.astype(int)
        yev = np.array([r["label"] for r in ev])
        best = None
        for lam in LAMS:
            pr = fit_ridge(Mtr, ytr, lam)
            sdev = pr(Mdev)
            thr = best_threshold(sdev, ydev_i)
            acc = ((sdev >= thr).astype(int) == ydev_i).mean()
            if best is None or acc > best[0]:
                best = (acc, lam)
        pr = fit_ridge(Mtr, ytr, best[1])
        thr = best_threshold(pr(Mdev), ydev_i)
        pred = (pr(Mev) >= thr).astype(int)
        return {
            "method": (f"Degree-2 expanded TF-IDF/lexical features, closed-form ridge (lambda={best[1]}), "
                       f"threshold selected on 10% internal dev (dev acc={best[0]:.4f})"),
            "num_train": len(tr), "num_eval": len(ev),
            "metrics": {"accuracy": accuracy_score(yev := np.array([r["label"] for r in ev]), pred),
                        "f1": f1_score(yev, pred)},
        }

    # stsb
    yev = np.array([r["label"] for r in ev], dtype=float)
    best = None
    for lam in LAMS:
        pr = fit_ridge(Mtr, ytr, lam)
        sd = pr(Mdev)
        score = (pearsonr(sd, ydev)[0] + spearmanr(sd, ydev)[0]) / 2
        if best is None or score > best[0]:
            best = (score, lam)
    pr = fit_ridge(Mtr, ytr, best[1])
    pred = pr(Mev)
    p, s = pearsonr(pred, yev)[0], spearmanr(pred, yev)[0]
    return {
        "method": (f"Degree-2 expanded TF-IDF/lexical features, closed-form ridge (lambda={best[1]}) "
                   f"selected on 10% internal dev (dev avg_corr={best[0]:.4f})"),
        "num_train": len(tr), "num_eval": len(ev),
        "metrics": {"avg_corr": (p + s) / 2, "pearson": p, "spearman": s},
    }


def main():
    run_datasets(3, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
