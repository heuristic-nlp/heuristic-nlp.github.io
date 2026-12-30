"""Iter 3: SNLI = larger closed-form ridge blended with block-wise quadratic-kernel ridge; MRPC/STS-B = CV-stacked trees + kernel ridges with train-only lexical-difference evidence."""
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iter2 as I2
import numpy as np, scipy.sparse as sp
from sklearn.preprocessing import normalize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import f1_score
CAT = 'sentence_pair'; gram = I2.gram; C = collections.Counter
BLEND = .5      # quadratic-kernel share for SNLI, chosen on an internal split (--dev)

def chol(K, Y, bs=4000):
    from scipy.linalg import cholesky, solve_triangular
    n = len(K); Y = Y.astype(np.float32).copy()
    for s in range(0, n, bs):
        e = min(n, s + bs); L = K[s:e, s:e] = cholesky(K[s:e, s:e], lower=True, check_finite=False); Y[s:e] = solve_triangular(L, Y[s:e], lower=True, check_finite=False)
        if e < n:
            K[e:, s:e] = solve_triangular(L, K[e:, s:e].T, lower=True, check_finite=False).T; Y[e:] -= K[e:, s:e] @ Y[s:e]
            for a in range(e, n, bs): K[a:, a:a + bs] -= K[a:, s:e] @ K[a:a + bs, s:e].T
    for s in reversed(range(0, n, bs)):
        e = min(n, s + bs)
        if e < n: Y[s:e] -= K[e:, s:e].T @ Y[e:]
        Y[s:e] = solve_triangular(K[s:e, s:e], Y[s:e], lower=True, trans=1, check_finite=False)
    return Y

def qrow(ph):       # compact features; their pairwise products come from the quadratic kernel
    f = I2.sf(ph); p = {I2.stem(w) for w in I2.tok(ph[0])} - I2.FN
    f = [x for x in f if x[:2] not in ('x=', 'y=', 't=')] + ['P=' + w for w in p] + ['bias']
    f += [f'{x}#{j}' for x in f if x[:3] in ('nm=', 'nM=', 'nb=', 'lr=') or x[:4] in ('nmb=', 'nml=') for j in range(2)]      # up-weight overlap counts
    return np.unique(np.array([hash(x) & (2 ** 22 - 1) for x in f], np.int32))
def qbuild(R):
    with I2.Pool(8) as p: H = p.map(qrow, R, chunksize=2000)
    return sp.csr_matrix((np.ones(sum(map(len, H)), np.float32), np.concatenate(H), np.cumsum([0] + [len(h) for h in H])), (len(H), 2 ** 22))
def quad(tr, y, te, lam, chunk, maxm):
    X, Z = qbuild(tr), qbuild(te); n = np.asarray(X.sum(0))[0]; idf = np.minimum(1., .35 + .65 * np.log(len(y) / (n + 1.)) / 8).astype(np.float32); keep = np.where(n >= 2)[0]; D = sp.diags(idf[keep])
    A, B = normalize(X[:, keep] @ D).tocsr(), normalize(Z[:, keep] @ D).tocsr(); S = 0; parts = np.array_split(np.random.RandomState(0).permutation(len(y)), -(-len(y) // chunk))[:maxm]
    for ix in parts:
        K = gram(A[ix], A[ix]); K += 1; K *= K; K[np.diag_indices(len(K))] += lam; T = np.eye(3)[y[ix]]; mu = T.mean(0); a = chol(K, T - mu); del K
        G = gram(B, A[ix]); G += 1; G *= G; S = S + G @ a + mu; print('block', flush=True)
    return S / len(parts)

def lexdiff(P, y, Q, loo):      # smoothed mean label of pairs that differ in / share a given word (leave-one-out on train)
    def ev(a, b): a, b = {I2.stem(w) for w in I2.tok(a)}, {I2.stem(w) for w in I2.tok(b)}; return [('d', w) for w in a ^ b] + [('s', w) for w in a & b]
    mu = y.mean(); S, N = C(), C()
    for p, t in zip(P, y):
        for e in ev(*p): S[e] += t - mu; N[e] += 1
    def f(p, t):
        r = {'d': [0.], 's': [0.]}
        for e in ev(*p):
            s, n = S[e], N[e]
            if t is not None: s, n = s - (t - mu), n - 1
            r[e[0]].append(s / (n + 8))
        return [sum(r['d']), min(r['d']), max(r['d']), sum(r['s']), min(r['s']), max(r['s'])]
    return np.array([f(p, t) for p, t in zip(P, y)]), np.array([f(q, None) for q in Q])
def small(T, y, E, trees=300, seeds=2):
    m = I2.Sim().fit([x for t in T for x in t])
    with I2.Pool(8) as p: X, Z = (np.array(p.starmap(m.f, R, chunksize=50)) for R in (T, E))
    a, b = lexdiff(T, y, E, True); X2, Z2 = np.hstack([X, a]), np.hstack([Z, b]); mu = y.mean()
    def std(A, B): m, s = A.mean(0), A.std(0) + 1e-6; return np.clip((A - m) / s, -5, 5), np.clip((B - m) / s, -5, 5)
    def models(X, X2, y, Z, Z2):
        out = [np.mean([ExtraTreesRegressor(trees, min_samples_leaf=l, max_features=.4, n_jobs=8, random_state=s).fit(U, y).predict(V) for s in range(seeds)], 0) for U, V, l in ((X, Z, 2), (X2, Z2, 3))]
        for U, V, g, l in ((X, Z, .1, .5), (X, Z, .4, 1.), (X2, Z2, .2, 1.)):
            A, B = std(U, V); out.append(I2.rbf(B, A, g) @ np.linalg.solve(I2.rbf(A, A, g) + l * np.eye(len(A)), y - mu) + mu)
        return np.array(out).T
    f = np.random.RandomState(1).permutation(len(y)) % 5; O = np.zeros((len(y), 5))
    for k in range(5): O[f == k] = models(X[f != k], X2[f != k], y[f != k], X[f == k], X2[f == k])
    P = models(X, X2, y, Z, Z2)
    # non-negative least-squares stacking weights from out-of-fold predictions
    from scipy.optimize import nnls
    w, _ = nnls(np.hstack([O - mu]), y - mu); w = .5 * w / w.sum() + .5 / 5; return P, P @ w, O @ w, w

def main(ds, dev):
    t0 = time.time(); ev = 'validation' if ds == 'stsb' else 'test'; a, b = ('premise', 'hypothesis') if ds == 'snli' else ('sentence1', 'sentence2'); tr = [r for r in load(CAT, ds, 'train') if r['label'] != -1]
    if dev:
        if ds == 'snli': ps = sorted({r[a] for r in tr}); random.Random(0).shuffle(ps); D = set(ps[:1500]); te = [r for r in tr if r[a] in D]; tr = [r for r in tr if r[a] not in D]; random.Random(1).shuffle(tr); tr = tr[:80000]
        else: random.Random(0).shuffle(tr); n = len(tr) // 4; te, tr = tr[:n], tr[n:]
    else: te = [r for r in load(CAT, ds, ev) if r['label'] != -1]
    y, g = np.array([r['label'] for r in tr]), np.array([r['label'] for r in te]); T, E = ([(r[a], r[b]) for r in R] for R in (tr, te))
    if ds == 'snli':
        l = 10.; acc = lambda s: 100 * np.mean(s.argmax(1) == g)
        if dev:
            L = I2.snli(T, y, E, 15000, [l])[l]; print('DEV snli lin', acc(L), round(time.time() - t0), flush=True)
            for lam in (1., 3.): S = quad(T, y, E, lam, 20000, 4); print('DEV snli quad', lam, acc(S), {c: round(acc((1 - c) * L + c * S), 2) for c in (.3, .5, .7)}, round(time.time() - t0), flush=True)
            return
        L = I2.snli(T, y, E, 40000, [l])[l]; print('linear part done', round(time.time() - t0), flush=True); S = quad(T, y, E, QL, 40000, 14); M = {'accuracy': acc((1 - BLEND) * L + BLEND * S)}; d = 'Closed-form ridge (40k lexical/cross features) + block-wise quadratic-kernel ridge blend'
    else:
        P, p, O, w = small(T, y.astype(float), E, *((200, 1) if dev else (500, 3))); th = .5
        if ds == 'mrpc':     # threshold from out-of-fold train predictions, shrunk toward .5
            c = np.linspace(.4, .6, 41); A = np.array([np.mean((O > x) == y) for x in c]); A = np.convolve(np.pad(A, 3, mode='edge'), np.ones(7) / 7, 'valid'); th = (c[A.argmax()] + .5) / 2
        sc = (lambda p, th=th: I2.corr(p, g)) if ds == 'stsb' else (lambda p, th=th: {'accuracy': 100 * np.mean((p > th) == g), 'f1': 100 * f1_score(g, p > th)})
        if dev: print('DEV', ds, [round(list(sc(P[:, i]).values())[0], 2) for i in range(5)], 'stack', sc(p), 'th.5', sc(p, .5), w.round(2), round(th, 3), round(time.time() - t0), flush=True); return
        M = sc(p); d = 'NNLS-stacked extra-trees + RBF kernel ridges on similarity and lexical-difference features'
    save(3, CAT, ds, d, ev, len(tr), len(te), M, t0)

QL = 1.
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['mrpc', 'stsb', 'snli']: main(d, '--dev' in sys.argv)
