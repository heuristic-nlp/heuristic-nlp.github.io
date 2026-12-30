"""Iteration 1 - sentence pairs: NB on hypothesis/novel-word features (SNLI), Jaccard threshold (MRPC),
TF-IDF cosine + closed-form least squares (STS-B)."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from common import MultinomialNB, load_split, run_datasets

CAT = "sentence_pair"
SPECS = [("snli", "test"), ("mrpc", "test"), ("stsb", "validation")]
TOKRE = re.compile(r"\w+|[^\w\s]")
NEG = {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "cannot", "without"}


def toks(s):
    return TOKRE.findall(s.lower())


def snli_feats(p, h):
    pt, ht = toks(p), toks(h)
    ps, hs = set(pt), set(ht)
    f = ["h:" + w for w in hs]
    f += ["new:" + w for w in hs - ps]
    f.append("ov:%d" % int(5 * len(hs & ps) / max(1, len(hs))))
    return f


def jaccard(a, b):
    sa, sb = set(toks(a)), set(toks(b))
    return len(sa & sb) / max(1, len(sa | sb))


def best_threshold(scores, y):
    cands = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 99)))
    accs = [((scores >= t).astype(int) == y).mean() for t in cands]
    return cands[int(np.argmax(accs))]


def run_dataset(ds, split):
    tr = load_split(CAT, ds, "train")
    ev = load_split(CAT, ds, split)

    if ds == "snli":
        tr = [r for r in tr if r["label"] != -1]
        ev = [r for r in ev if r["label"] != -1]
        ytr = np.array([r["label"] for r in tr])
        yev = np.array([r["label"] for r in ev])
        vec = CountVectorizer(analyzer=lambda d: d, binary=True)
        X = vec.fit_transform([snli_feats(r["premise"], r["hypothesis"]) for r in tr])
        nb = MultinomialNB(alpha=1.0).fit(X, ytr, 3)
        pred = nb.predict(vec.transform([snli_feats(r["premise"], r["hypothesis"]) for r in ev]))
        return {
            "method": "Hypothesis-word + novel-word (not in premise) features, multinomial NB (alpha=1)",
            "num_train": len(tr), "num_eval": len(ev),
            "metrics": {"accuracy": accuracy_score(yev, pred)},
        }

    if ds == "mrpc":
        ytr = np.array([r["label"] for r in tr])
        yev = np.array([r["label"] for r in ev])
        jtr = np.array([jaccard(r["sentence1"], r["sentence2"]) for r in tr])
        jev = np.array([jaccard(r["sentence1"], r["sentence2"]) for r in ev])
        thr = best_threshold(jtr, ytr)
        pred = (jev >= thr).astype(int)
        return {
            "method": "Word-Jaccard similarity with accuracy-optimal threshold fit on train",
            "num_train": len(tr), "num_eval": len(ev),
            "metrics": {"accuracy": accuracy_score(yev, pred), "f1": f1_score(yev, pred)},
        }

    # stsb
    ytr = np.array([r["label"] for r in tr], dtype=float)
    yev = np.array([r["label"] for r in ev], dtype=float)
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    vec.fit([r["sentence1"] for r in tr] + [r["sentence2"] for r in tr])

    def cos(rows):
        A = vec.transform([r["sentence1"] for r in rows])
        B = vec.transform([r["sentence2"] for r in rows])
        return np.asarray(A.multiply(B).sum(1)).ravel()

    Xtr = np.c_[np.ones(len(tr)), cos(tr)]
    Xev = np.c_[np.ones(len(ev)), cos(ev)]
    w = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    pred = Xev @ w
    p, s = pearsonr(pred, yev)[0], spearmanr(pred, yev)[0]
    return {
        "method": "TF-IDF cosine similarity + closed-form least-squares regression on train",
        "num_train": len(tr), "num_eval": len(ev),
        "metrics": {"avg_corr": (p + s) / 2, "pearson": p, "spearman": s},
    }


def main():
    run_datasets(1, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
