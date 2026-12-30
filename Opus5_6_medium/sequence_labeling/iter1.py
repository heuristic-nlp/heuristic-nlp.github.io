"""Iter 1: first-order HMM with suffix/shape back-off emissions, Viterbi decoding."""
import os, sys, json, time, re, math, random, collections
ROOT = '/path/to/heuristic-nlp'
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(cat, ds, split):
    with open(f'{ROOT}/benchmark/{cat}/{ds}/{split}.jsonl', encoding='utf-8') as f:
        return [json.loads(l) for l in f]

def save(it, cat, ds, method, split, ntr, nev, metrics, t0):
    r = dict(iteration=it, category=cat, dataset=ds, method=method, eval_split=split, num_train=ntr,
             num_eval=nev, metrics={k: round(float(v), 5) for k, v in metrics.items()}, elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(f'{OUT}/results/iter{it}', exist_ok=True)
    json.dump(r, open(f'{OUT}/results/iter{it}/{cat}__{ds}.json', 'w'), indent=2)
    print('RESULT', it, ds, r['metrics'], r['elapsed_sec'], flush=True)
import numpy as np
from seqeval.metrics import f1_score
CAT = 'sequence_labeling'
C = collections.Counter

def shape(w):
    s = 'd' if w.isdigit() else 'D' if any(c.isdigit() for c in w) else 'U' if w.isupper() and len(w) > 1 else 'C' if w[:1].isupper() else 'p' if not any(c.isalnum() for c in w) else 'l'
    return s + ('@' if w[0] in '@#' else '')

class HMM:
    def fit(self, S, T):
        self.tags = sorted({t for ts in T for t in ts}); ix = {t: i for i, t in enumerate(self.tags)}; K = len(ix); self.K = K
        self.A = np.full((K + 1, K + 1), 0.01); self.prior = np.zeros(K)
        self.E = collections.defaultdict(lambda: np.zeros(K)); self.S = collections.defaultdict(lambda: np.zeros(K))
        freq = C(w for s in S for w in s)
        for s, ts in zip(S, T):
            p = K
            for w, t in zip(s, ts):
                t = ix[t]; self.A[p, t] += 1; p = t; self.prior[t] += 1; self.E[w][t] += 1
                if freq[w] <= 5:                       # rare words model the unknown distribution
                    for l in range(0, 5): self.S[shape(w), w.lower()[-l:] if l else ''][t] += 1
            self.A[p, K] += 1
        self.A = np.log(self.A / self.A.sum(1, keepdims=True)); self.prior /= self.prior.sum()
        self.cache = {}
        return self
    def emit(self, w):
        if w in self.cache: return self.cache[w]
        p = self.prior.copy()
        for l in range(0, 5):
            c = self.S.get((shape(w), w.lower()[-l:] if l else ''))
            if c is not None: p = (c + 3 * p) / (c.sum() + 3)
        c = self.E.get(w)
        if c is not None: p = (c + 0.5 * p) / (c.sum() + 0.5)
        r = self.cache[w] = np.log(p + 1e-9) - np.log(self.prior)
        return r
    def decode(self, s):
        K = self.K; d = self.A[K, :K] + self.emit(s[0]); B = []
        for w in s[1:]:
            m = d[:, None] + self.A[:K, :K]; b = m.argmax(0); B.append(b); d = m[b, range(K)] + self.emit(w)
        k = int((d + self.A[:K, K]).argmax()); o = [k]
        for b in reversed(B): k = int(b[k]); o.append(k)
        return [self.tags[i] for i in reversed(o)]

def data(ds, split):
    R = load(CAT, ds, split)
    if ds == 'ud_ewt_pos': return zip(*[(r['tokens'], r['upos']) for r in R if r['tokens']])
    n = json.load(open(f'{ROOT}/benchmark/{CAT}/{ds}/metadata.json'))['label_schemas']['ner_tags']['names']
    return zip(*[(r['tokens'], [n[t] for t in r['ner_tags']]) for r in R if r['tokens']])

def main(ds):
    t0 = time.time(); S, T = data(ds, 'train'); X, Y = data(ds, 'test')
    h = HMM().fit(S, T); P = [h.decode(x) for x in X]
    m = {'token_accuracy': 100 * np.mean([a == b for p, y in zip(P, Y) for a, b in zip(p, y)])}
    if ds != 'ud_ewt_pos': m = {'entity_f1': 100 * f1_score(list(Y), P), **m}
    save(1, CAT, ds, 'Bigram HMM with shape/suffix back-off emissions + Viterbi', 'test', len(S), len(X), m, t0)

for d in sys.argv[1:] or ['conll2003', 'ud_ewt_pos', 'wnut17']:
    main(d)
