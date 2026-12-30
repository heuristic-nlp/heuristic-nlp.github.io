"""Shared helpers for the Haiku5_5_medium NLP heuristic-learning workspace (non-neural only)."""
import collections
import json
import os
import random
import re
import string
import time

import numpy as np
import scipy.sparse as sp

BENCH = "/path/to/heuristic-nlp/benchmark"
WS = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("HL_OUT", os.path.join(WS, "results"))
CACHE = os.environ.get("HL_CACHE", os.path.join(WS, "cache"))
LIMIT = int(os.environ.get("HL_LIMIT", "0"))  # smoke-test only; 0 = full data


def ds_dir(cat, ds):
    return os.path.join(BENCH, cat, ds)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_meta(cat, ds):
    with open(os.path.join(ds_dir(cat, ds), "metadata.json"), encoding="utf-8") as f:
        return json.load(f)


def load_split(cat, ds, split):
    rows = read_jsonl(os.path.join(ds_dir(cat, ds), f"{split}.jsonl"))
    if not LIMIT or LIMIT >= len(rows):
        return rows
    # smoke-test only: random fixed-seed subset (files may be sorted by label)
    idx = sorted(random.Random(0).sample(range(len(rows)), LIMIT))
    return [rows[i] for i in idx]


def split_dev(rows, frac=0.1, seed=0, n=None):
    """Carve an internal dev set out of TRAIN rows only. Eval splits are never touched here."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    k = n if n is not None else max(1, int(len(rows) * frac))
    dev_ids = set(idx[:k])
    train = [r for i, r in enumerate(rows) if i not in dev_ids]
    dev = [r for i, r in enumerate(rows) if i in dev_ids]
    return train, dev


def write_result(iteration, category, dataset, method, eval_split, num_train, num_eval, metrics, elapsed):
    d = os.path.join(RESULTS, f"iter{iteration}")
    os.makedirs(d, exist_ok=True)
    out = {
        "iteration": iteration,
        "category": category,
        "dataset": dataset,
        "method": method,
        "eval_split": eval_split,
        "num_train": num_train,
        "num_eval": num_eval,
        "metrics": {k: round(float(v), 5) for k, v in metrics.items()},
        "elapsed_sec": round(elapsed, 1),
    }
    with open(os.path.join(d, f"{category}__{dataset}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out), flush=True)
    return out


def run_datasets(iteration, category, specs, fn):
    for ds, split in specs:
        t0 = time.time()
        r = fn(ds, split)
        write_result(iteration, category, ds, r["method"], split, r["num_train"], r["num_eval"],
                     r["metrics"], time.time() - t0)


class MultinomialNB:
    """Closed-form counting Naive Bayes (no gradient training)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y, K):
        Y = sp.csr_matrix((np.ones(len(y)), (y, np.arange(len(y)))), shape=(K, len(y)))
        counts = (Y @ X).toarray()
        self.logprior = np.log(np.bincount(y, minlength=K) / len(y))
        c = counts + self.alpha
        self.flogp = np.log(c / c.sum(1, keepdims=True))
        return self

    def scores(self, X):
        return np.asarray(X @ self.flogp.T) + self.logprior

    def predict(self, X):
        return self.scores(X).argmax(1)


# ---- SQuAD official normalisation / metrics ----
_PUNCT = set(string.punctuation)


def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_f1(pred, gold):
    p, g = _norm(pred).split(), _norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def squad_em(pred, gold):
    return float(_norm(pred) == _norm(gold))
