"""Iteration 2 - sentence pairs: richer lexical/alignment features with closed-form least squares
(MRPC/STS-B) and bigram + missing-word features for SNLI NB."""
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from common import MultinomialNB, load_split, run_datasets
from iter1 import CAT, SPECS, NEG, toks, snli_feats, best_threshold


def snli_feats2(p, h):
    pt, ht = toks(p), toks(h)
    ps, hs = set(pt), set(ht)
    f = snli_feats(p, h)
    f += ["hb:%s_%s" % (a, b) for a, b in zip(ht, ht[1:])]
    f += ["miss:" + w for w in ps - hs]
    f.append("negh:%d" % bool(hs & NEG))
    f.append("negmis:%d" % (bool(hs & NEG) != bool(ps & NEG)))
    return f


def pair_feats(a, b):
    ta, tb = toks(a), toks(b)
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    ba, bb = set(zip(ta, ta[1:])), set(zip(tb, tb[1:]))
    ca = {w for w in a.split()[1:] if w[:1].isupper()}
    cb = {w for w in b.split()[1:] if w[:1].isupper()}
    mx = max(len(ta), len(tb), 1)
    return [
        inter / max(1, len(sa | sb)),
        inter / max(1, min(len(sa), len(sb))),
        len(ba & bb) / max(1, len(ba | bb)),
        min(len(ta), len(tb)) / mx,
        abs(len(ta) - len(tb)) / mx,
        len(ca & cb) / max(1, len(ca | cb)),
        float((bool(sa & NEG)) != (bool(sb & NEG))),
        difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio(),
    ]


def build_matrix(rows, vec):
    A = [r["sentence1"] for r in rows]
    B = [r["sentence2"] for r in rows]
    TA, TB = vec.transform(A), vec.transform(B)
    cos = np.asarray(TA.multiply(TB).sum(1)).ravel()
    F = np.array([pair_feats(a, b) for a, b in zip(A, B)])
    return np.c_[cos, F]


def fit_lstsq(M, y):
    X = np.c_[np.ones(len(M)), M]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def apply_lstsq(w, M):
    return np.c_[np.ones(len(M)), M] @ w


def run_dataset(ds, split, alpha=0.5):
    tr = load_split(CAT, ds, "train")
    ev = load_split(CAT, ds, split)

    if ds == "snli":
        tr = [r for r in tr if r["label"] != -1]
        ev = [r for r in ev if r["label"] != -1]
        ytr = np.array([r["label"] for r in tr])
        yev = np.array([r["label"] for r in ev])
        vec = CountVectorizer(analyzer=lambda d: d, binary=True, min_df=2)
        X = vec.fit_transform([snli_feats2(r["premise"], r["hypothesis"]) for r in tr])
        nb = MultinomialNB(alpha=alpha).fit(X, ytr, 3)
        pred = nb.predict(vec.transform([snli_feats2(r["premise"], r["hypothesis"]) for r in ev]))
        return {
            "method": "Hyp unigram/bigram + novel-word + missing-premise-word + negation features, NB (alpha=0.5, min_df=2)",
            "num_train": len(tr), "num_eval": len(ev),
            "metrics": {"accuracy": accuracy_score(yev, pred)},
        }

    tvec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    tvec.fit([r["sentence1"] for r in tr] + [r["sentence2"] for r in tr])
    Mtr, Mev = build_matrix(tr, tvec), build_matrix(ev, tvec)

    if ds == "mrpc":
        ytr = np.array([r["label"] for r in tr], dtype=float)
        yev = np.array([r["label"] for r in ev])
        w = fit_lstsq(Mtr, ytr)
        thr = best_threshold(apply_lstsq(w, Mtr), ytr)
        pred = (apply_lstsq(w, Mev) >= thr).astype(int)
        return {
            "method": "TF-IDF cosine + lexical overlap/bigram/casing/negation/char-ratio features, least-squares score + train-tuned threshold",
            "num_train": len(tr), "num_eval": len(ev),
            "metrics": {"accuracy": accuracy_score(yev, pred), "f1": f1_score(yev, pred)},
        }

    # stsb
    ytr = np.array([r["label"] for r in tr], dtype=float)
    yev = np.array([r["label"] for r in ev], dtype=float)
    w = fit_lstsq(Mtr, ytr)
    pred = apply_lstsq(w, Mev)
    p, s = pearsonr(pred, yev)[0], spearmanr(pred, yev)[0]
    return {
        "method": "TF-IDF cosine + lexical overlap/bigram/casing/negation/char-ratio features, closed-form least squares",
        "num_train": len(tr), "num_eval": len(ev),
        "metrics": {"avg_corr": (p + s) / 2, "pearson": p, "spearman": s},
    }


def main():
    run_datasets(2, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
