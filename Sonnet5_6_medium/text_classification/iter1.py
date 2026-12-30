import json, os, re, sys, time, math, random, collections
import numpy as np
import scipy.sparse as sp
ROOT = '/path/to/heuristic-nlp'
DATA = ROOT + '/benchmark'
ME = ROOT + '/Sonnet5_6_medium'

def load(cat, ds, split):
    with open(f'{DATA}/{cat}/{ds}/{split}.jsonl', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

def meta(cat, ds):
    return json.load(open(f'{DATA}/{cat}/{ds}/metadata.json'))

def save(it, cat, ds, method, split, ntr, nev, metrics, t0):
    d = f'{ME}/results/iter{it}'
    os.makedirs(d, exist_ok=True)
    r = dict(iteration=it, category=cat, dataset=ds, method=method, eval_split=split,
             num_train=ntr, num_eval=nev, metrics={k: round(float(v), 5) for k, v in metrics.items()},
             elapsed_sec=round(time.time() - t0, 1))
    json.dump(r, open(f'{d}/{cat}__{ds}.json', 'w'), indent=2)
    print(json.dumps(r), flush=True)

def ridge(X, Y, alpha=1.0, maxd=26000):
    """Ridge regression solved exactly by one Cholesky factorisation (no iterative or gradient solver).
    n <= maxd: dual form on all features. Otherwise: primal form; the most correlated features are kept as is, all others are signed-hashed into the remaining columns."""
    from scipy.linalg import cho_factor, cho_solve
    X = X.tocsr().astype(np.float32)
    Y = np.asarray(Y, np.float32)
    if Y.ndim == 1: Y = Y[:, None]
    n, D = X.shape
    df = np.bincount(X.indices, minlength=D)
    act = np.flatnonzero(df)
    W = np.zeros((D, Y.shape[1]), np.float32)
    if n <= maxd and len(act) > n:
        Xa = X[:, act].tocsc()
        freq = np.diff(Xa.indptr) > max(50, n // 50)
        K = np.zeros((n, n))
        F = np.flatnonzero(freq)
        for s in range(0, len(F), 4000):
            B = Xa[:, F[s:s + 4000]].toarray()
            K += B @ B.T
        R = Xa[:, np.flatnonzero(~freq)].tocsr(); Rt = R.T.tocsr()
        for s in range(0, n, 4000):
            K[s:s + 4000] += (R[s:s + 4000] @ Rt).toarray()
        K[np.diag_indices(n)] += alpha
        A = cho_solve(cho_factor(K, overwrite_a=True, check_finite=False), Y.astype(np.float64), check_finite=False)
        W[act] = Xa.T @ A.astype(np.float32)
        return W
    P_ = None
    if len(act) > maxd:
        XtY = X.T @ (Y - Y.mean(0))
        sq = np.asarray(X.multiply(X).sum(0)).ravel()
        score = np.abs(XtY).max(1)[act] / np.sqrt(sq[act] + alpha)
        order = act[np.argsort(-score, kind='stable')]
        head, tail = order[:maxd * 2 // 3], order[maxd * 2 // 3:]
        nb = maxd - len(head)
        rs = np.random.RandomState(0)
        rows = np.concatenate([head, tail])
        cols = np.concatenate([np.arange(len(head)), len(head) + rs.randint(0, nb, len(tail))])
        sign = np.concatenate([np.ones(len(head)), rs.choice([-1.0, 1.0], len(tail))]).astype(np.float32)
        P_ = sp.csr_matrix((sign, (rows, cols)), shape=(D, maxd))
        Xa = (X @ P_).tocsr()
        act = np.arange(maxd)
    else:
        Xa = X[:, act].tocsr()
    B = np.asarray(Xa.T @ Y, np.float64)
    G = np.zeros((len(act), len(act)), order='F')
    step = max(1, n // 12)
    for s in range(0, n, step):
        C = Xa[s:s + step].astype(np.float64)
        P = (C.T.tocsr() @ C).tocoo()
        G[P.row, P.col] += P.data
        del P
    G[np.diag_indices(len(act))] += alpha
    w = cho_solve(cho_factor(G, overwrite_a=True, check_finite=False), B, check_finite=False).astype(np.float32)
    if P_ is not None: return np.asarray(P_ @ w, np.float32)
    W[act] = w
    return W

from sklearn.feature_extraction.text import CountVectorizer
CAT = 'text_classification'
SETS = {'ag_news': ('test', 'text'), 'imdb': ('test', 'text'), 'sst2': ('validation', 'sentence')}

def get(ds):
    split, f = SETS[ds]
    tr, ev = load(CAT, ds, 'train'), load(CAT, ds, split)
    clean = lambda s: s.replace('<br />', ' ').replace('\\', ' ')
    return [clean(r[f]) for r in tr], np.array([r['label'] for r in tr]), \
            [clean(r[f]) for r in ev], np.array([r['label'] for r in ev]), split

def nb_fit(X, y, a=1.0):
    K = y.max() + 1
    C = np.vstack([np.asarray(X[y == k].sum(0)).ravel() for k in range(K)]) + a
    W = np.log(C / C.sum(1, keepdims=True))
    return W, np.log(np.bincount(y) / len(y))

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        xtr, ytr, xev, yev, split = get(ds)
        v = CountVectorizer(ngram_range=(1, 2), binary=True, token_pattern=r"\w+|[!?]")
        X = v.fit_transform(xtr); Xe = v.transform(xev)
        W, pri = nb_fit(X, ytr)
        pred = (Xe @ W.T + pri).argmax(1)
        save(1, CAT, ds, 'Multinomial naive Bayes, binarized word uni+bigrams', split, len(ytr), len(yev),
             {'accuracy': 100 * (pred == yev).mean()}, t0)

if __name__ == '__main__':
    main()
