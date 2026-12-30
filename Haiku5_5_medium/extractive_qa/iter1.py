"""Iteration 1 - extractive QA: question-overlap sentence retrieval + fixed-length span (median answer
length learned from train). No null prediction."""
import collections
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

from common import load_split, run_datasets, squad_em, squad_f1

CAT = "extractive_qa"
SPECS = [("squad_v1", "validation"), ("squad_v2", "validation"), ("adversarial_qa", "validation")]
TOKRE = re.compile(r"\w+")
STOP = set("a an the of in on at to for by with and or is are was were be been being what which who whom "
           "whose when where why how did does do that this it its as from".split())
WH = ["how many", "how much", "what", "which", "who", "whom", "whose", "when", "where", "why", "how"]


def wh_type(q):
    ql = q.lower()
    for w in WH:
        if w in ql:
            return w.replace(" ", "_")
    return "other"


def tokenize(ctx):
    return [(m.start(), m.end(), m.group()) for m in TOKRE.finditer(ctx)]


def sentence_ids(ctx, spans):
    sid, s = [], 0
    for k, (a, _, _) in enumerate(spans):
        if k > 0 and re.search(r"[.!?]", ctx[spans[k - 1][1]:a]):
            s += 1
        sid.append(s)
    return sid


def question_words(q):
    return {w.lower() for w in TOKRE.findall(q)} - STOP


def answer_iter1(ctx, q, L):
    spans = tokenize(ctx)
    if not spans:
        return ""
    sid = sentence_ids(ctx, spans)
    qw = question_words(q)
    score = collections.Counter(sid[k] for k, (_, _, w) in enumerate(spans) if w.lower() in qw)
    best = max(set(sid), key=lambda s: (score[s], -s))
    idx = [k for k in range(len(spans)) if sid[k] == best]
    hits = [k for k in idx if spans[k][2].lower() in qw]
    start = hits[-1] + 1 if hits else idx[0]
    end = min(start + L, idx[-1] + 1)
    if start >= end:
        start, end = idx[0], min(idx[0] + L, idx[-1] + 1)
    return ctx[spans[start][0]:spans[end - 1][1]]


def evaluate_qa(rows, preds):
    f1s, ems = [], []
    for r, p in zip(rows, preds):
        golds = r["answers"]["text"] or [""]
        f1s.append(max(squad_f1(p, g) for g in golds))
        ems.append(max(squad_em(p, g) for g in golds))
    return {"f1": float(np.mean(f1s)), "em": float(np.mean(ems))}


def run_dataset(ds, split):
    tr = load_split(CAT, ds, "train")
    ev = load_split(CAT, ds, split)
    lens = [len(TOKRE.findall(r["answers"]["text"][0])) for r in tr if r["answers"]["text"]]
    L = max(1, int(np.median(lens)))
    preds = [answer_iter1(r["context"], r["question"], L) for r in ev]
    return {
        "method": f"Question-overlap sentence retrieval + fixed {L}-token span after last question-term hit",
        "num_train": len(tr),
        "num_eval": len(ev),
        "metrics": evaluate_qa(ev, preds),
    }


def main():
    run_datasets(1, CAT, SPECS, run_dataset)


if __name__ == "__main__":
    main()
