"""Iter 2: exact (Cholesky) least-squares classifier on NB log-count-ratio scaled uni+bigrams, solved in the dual."""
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
import numpy as np, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
CAT = 'text_classification'
LAM = {'ag_news': 1.0, 'imdb': 1.0, 'sst2': 3.0}   # chosen on internal train splits (--dev)

def gram(A, B, step=1000):
    """Dense float32 A @ B.T computed in parallel row blocks."""
    G = np.empty((A.shape[0], B.shape[0]), np.float32); Bt = B.T.tocsr()
    def f(i): G[i:i + step] = (A[i:i + step] @ Bt).toarray()
    with ThreadPoolExecutor(8) as p: list(p.map(f, range(0, A.shape[0], step)))
    return G

def chol_solve(K, Y, bs=4000):
    """Blocked in-place Cholesky solve of K a = Y (K overwritten; lower triangle)."""
    from scipy.linalg import cholesky, solve_triangular
    n = len(K); Y = Y.astype(np.float32).copy()
    for s in range(0, n, bs):
        e = min(n, s + bs); L = K[s:e, s:e] = cholesky(K[s:e, s:e], lower=True, check_finite=False)
        Y[s:e] = solve_triangular(L, Y[s:e], lower=True, check_finite=False)
        if e < n:
            K[e:, s:e] = solve_triangular(L, K[e:, s:e].T, lower=True, check_finite=False).T
            Y[e:] -= K[e:, s:e] @ Y[s:e]
            for a in range(e, n, bs): K[a:, a:a + bs] -= K[a:, s:e] @ K[a:a + bs, s:e].T
    for s in reversed(range(0, n, bs)):
        e = min(n, s + bs)
        if e < n: Y[s:e] -= K[e:, s:e].T @ Y[e:]
        Y[s:e] = solve_triangular(K[s:e, s:e], Y[s:e], lower=True, trans=1, check_finite=False)
    return Y

def views(tr, y, te):
    """L2-normalised binary counts scaled by the class log-count ratio (root-sum-square over classes if k > 2)."""
    v = CountVectorizer(ngram_range=(1, 2), token_pattern=r"\w+|[^\w\s]", binary=True, min_df=2, dtype=np.float32)
    X, Z = v.fit_transform(tr), v.transform(te); k = y.max() + 1; R = []
    for c in range(k):
        p, q = np.asarray(X[y == c].sum(0))[0] + 1, np.asarray(X[y != c].sum(0))[0] + 1
        R.append(np.log(p / p.sum() / (q / q.sum())))
    r = sp.diags(np.sqrt(np.mean(np.square(R), 0)).astype(np.float32))
    return normalize(X @ r).tocsr(), normalize(Z @ r).tocsr()

def fit_predict(tr, y, te, lams, chunk=70000):
    A, B = views(tr, y, te); k = y.max() + 1; S = {l: 0 for l in lams}; m = -(-len(y) // chunk); o = np.random.RandomState(0).permutation(len(y))
    for part in np.array_split(o, m):          # divide-and-conquer kernel ridge: exact solve per block, averaged
        Ap = A[part]; K, Kt = gram(Ap, Ap), gram(B, Ap); T = np.eye(k)[y[part]]; mu = T.mean(0)
        for l in lams:
            G = K.copy() if len(lams) > 1 else K
            G[np.diag_indices(len(G))] += l
            S[l] = S[l] + Kt @ chol_solve(G, T - mu) + mu
    return {l: s.argmax(1) for l, s in S.items()}

def split(ds, tr, f, seed=0, ndev=3000, ntr=22000):
    """Internal dev from train. SST-2 train holds sub-phrases, so dev = long items and any train item sharing one is dropped."""
    R = tr[:]; random.Random(seed).shuffle(R)
    if ds != 'sst2': return R[ndev:ndev + ntr], R[:ndev]
    L = [r for r in R if len(r['sentence'].split()) >= 10][:1500]; D = ' | '.join(' ' + r['sentence'].strip() + ' ' for r in L); ids = {r['idx'] for r in L}
    longs = {' '.join(r['sentence'].split()[i:i + 6]) for r in L for i in range(len(r['sentence'].split()) - 5)}
    ok = lambda r: r['idx'] not in ids and (' ' + r['sentence'].strip() + ' ') not in D and not any(' '.join(r['sentence'].split()[i:i + 6]) in longs for i in range(len(r['sentence'].split()) - 5))
    return [r for r in R[len(L):] if ok(r)][:ntr * 2], L

def main(ds, dev):
    t0 = time.time(); f, ev = ('sentence', 'validation') if ds == 'sst2' else ('text', 'test')
    tr = load(CAT, ds, 'train')
    if dev: tr, te = split(ds, tr, f)
    else: te = load(CAT, ds, ev)
    y, g = np.array([r['label'] for r in tr]), np.array([r['label'] for r in te])
    P = fit_predict([r[f] for r in tr], y, [r[f] for r in te], [1.] if dev else [LAM[ds]], 40000 if ds == 'ag_news' else 70000)
    if dev: print('DEV', ds, len(tr), {l: round(100 * np.mean(p == g), 2) for l, p in P.items()}, round(time.time() - t0), flush=True)
    else: save(2, CAT, ds, 'Exact kernel (dual) ridge on NB-log-ratio scaled word uni+bigrams', ev, len(tr), len(te), {'accuracy': 100 * np.mean(P[LAM[ds]] == g)}, t0)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['ag_news', 'imdb', 'sst2']: main(d, '--dev' in sys.argv)
