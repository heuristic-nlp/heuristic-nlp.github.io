"""Iter 1: SNLI = Naive Bayes over hypothesis n-grams + overlap bins; MRPC/STS-B = least squares on overlap features."""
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
from scipy.stats import pearsonr, spearmanr
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction import FeatureHasher
from sklearn.metrics import f1_score
CAT = 'sentence_pair'
tok = lambda s: re.findall(r"\w+|[^\w\s]", s.lower())

def nb_feats(p, h):
    p, h = tok(p), tok(h); P = set(p); miss = [w for w in h if w not in P]
    f = ['h=' + w for w in h] + ['b=' + a + ' ' + b for a, b in zip(['<s>'] + h, h + ['</s>'])] + ['m=' + w for w in miss]
    return set(f + [f'nm={min(len(miss), 8)}', f'r={int(5 * len(miss) / max(1, len(h)))}', f'l={min(len(h), 15)}'])

def ov(a, b, idf):
    a, b = tok(a), tok(b); r = [1.0]
    for n in (1, 2, 3):
        A = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}; B = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
        r += [len(A & B) / max(1, len(A)), len(A & B) / max(1, len(B)), 2 * len(A & B) / max(1, len(A) + len(B))]
    A, B = set(a), set(b); w = lambda S: sum(idf.get(x, idf['']) for x in S)
    return r + [w(A & B) / max(1e-9, w(A | B)), abs(len(a) - len(b)) / max(len(a), len(b)), float(a == b)]

def main(ds):
    t0 = time.time(); ev = 'validation' if ds == 'stsb' else 'test'
    a, b = ('premise', 'hypothesis') if ds == 'snli' else ('sentence1', 'sentence2')
    tr, te = [[r for r in load(CAT, ds, s) if r['label'] != -1] for s in ('train', ev)]
    y, g = np.array([r['label'] for r in tr]), np.array([r['label'] for r in te])
    if ds == 'snli':
        H = FeatureHasher(2 ** 21, input_type='string', alternate_sign=False)
        m = MultinomialNB(alpha=0.5).fit(H.transform(nb_feats(r[a], r[b]) for r in tr), y)
        p = m.predict(H.transform(nb_feats(r[a], r[b]) for r in te)); M = {'accuracy': 100 * np.mean(p == g)}; d = 'Naive Bayes on hypothesis n-grams + overlap bins'
    else:
        df = collections.Counter(w for r in tr for s in (a, b) for w in set(tok(r[s]))); N = 2 * len(tr)
        idf = {w: math.log(N / c) for w, c in df.items()}; idf[''] = math.log(N)
        F = lambda R: np.array([ov(r[a], r[b], idf) for r in R]); X = F(tr)
        w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ y); p = F(te) @ w; d = 'Closed-form least squares on n-gram/idf overlap features'
        if ds == 'mrpc': p = (p > .5).astype(int); M = {'accuracy': 100 * np.mean(p == g), 'f1': 100 * f1_score(g, p)}
        else:
            u, v = 100 * pearsonr(p, g)[0], 100 * spearmanr(p, g)[0]; M = {'avg_corr': (u + v) / 2, 'pearson': u, 'spearman': v}
    save(1, CAT, ds, d, ev, len(tr), len(te), M, t0)

for d in sys.argv[1:] or ['snli', 'mrpc', 'stsb']:
    main(d)
