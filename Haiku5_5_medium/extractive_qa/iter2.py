"""Iteration 2 - extractive QA: token-level Naive Bayes answer-likelihood (train counts) + max-scoring span search."""
import collections
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from common import load_split, run_datasets
from iter1 import CAT, SPECS, STOP, tokenize, sentence_ids, question_words, wh_type, evaluate_qa, TOKRE

TRAIN_CAP = 30000  # random subset of train used for the token NB statistics (training split only)


def shape(w):
    if any(c.isdigit() for c in w):
        return "D"
    if w[:1].isupper():
        return "C"
    return "l"


def example_feats(ctx, q):
    """Returns (spans, per-token feature tuples, allowed mask for top-2 sentences by question overlap)."""
    spans = tokenize(ctx)
    n = len(spans)
    if n == 0:
        return spans, [], []
    sid = sentence_ids(ctx, spans)
    qw = question_words(q)
    wh = wh_type(q)
    words = [w for _, _, w in spans]
    lw = [w.lower() for w in words]
    inq = [1 if x in qw else 0 for x in lw]
    pref = [0]
    for x in inq:
        pref.append(pref[-1] + x)
    sc = collections.Counter()
    for k in range(n):
        if inq[k]:
            sc[sid[k]] += 1
    top2 = set(sorted(set(sid), key=lambda s: (-sc[s], s))[:2])
    rank = {s: r for r, s in enumerate(sorted(set(sid), key=lambda s: (-sc[s], s))[:3])}
    feats, allowed = [], []
    for k in range(n):
        win = pref[min(n, k + 4)] - pref[max(0, k - 3)] - inq[k]
        sh = shape(words[k])
        feats.append(("inq:%d" % inq[k], "sh:" + sh, "stop:%d" % (lw[k] in STOP),
                      "win:%d" % min(win, 3), "rk:%d" % rank.get(sid[k], 3), "wh:%s|%s" % (wh, sh)))
        allowed.append(sid[k] in top2)
    return spans, feats, allowed


def labels(r, spans):
    lab = [0] * len(spans)
    a = r["answers"]
    if a["text"] and a["answer_start"]:
        s = a["answer_start"][0]
        e = s + len(a["text"][0])
        for k, (x, y, _) in enumerate(spans):
            if x >= s and y <= e:
                lab[k] = 1
    return lab


def train_nb(rows):
    pos, neg = collections.Counter(), collections.Counter()
    npos = nneg = 0
    for r in rows:
        spans, feats, _ = example_feats(r["context"], r["question"])
        if not spans:
            continue
        for fs, l in zip(feats, labels(r, spans)):
            if l:
                pos.update(fs)
                npos += 1
            else:
                neg.update(fs)
                nneg += 1
    W = {}
    for f in set(pos) | set(neg):
        W[f] = math.log((pos[f] + 1) / (npos + 2)) - math.log((neg[f] + 1) / (nneg + 2))
    return W


def prepare(r, W):
    spans, feats, allowed = example_feats(r["context"], r["question"])
    if not spans:
        return None
    sc = [sum(W.get(f, 0.0) for f in fs) for fs in feats]
    return spans, sc, allowed


def decode(item, ctx, b, maxlen):
    """Best contiguous span inside top-2 sentences maximising sum(token score + b). Returns (text, score)."""
    if item is None:
        return "", -1e9
    spans, sc, allowed = item
    n = len(sc)
    P = [0.0]
    for s in sc:
        P.append(P[-1] + s + b)
    best = (-1e18, 0, 0)
    for i in range(n):
        if not allowed[i]:
            continue
        for j in range(i, min(n, i + maxlen)):
            if not allowed[j]:
                break
            v = P[j + 1] - P[i]
            if v > best[0]:
                best = (v, i, j)
    v, i, j = best
    return ctx[spans[i][0]:spans[j][1]], v


def run_dataset(ds, split):
    tr = load_split(CAT, ds, "train")
    sub = random.Random(0).sample(tr, min(TRAIN_CAP, len(tr)))
    W = train_nb(sub)
    ev = load_split(CAT, ds, split)
    preds = []
    for r in ev:
        text, _ = decode(prepare(r, W), r["context"], 0.0, 10)
        preds.append(text)
    return {
        "method": "Token-level Naive Bayes answer likelihood (question overlap, shape, window, sentence-rank, wh-type features) + max-scoring span (<=10 tokens) in top-2 sentences",
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": evaluate_qa(ev, preds),
    }


def main():
    run_datasets(2, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
