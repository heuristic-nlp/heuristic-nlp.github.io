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

def ridge(X, Y, alpha=1.0, maxd=30000):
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
import zlib, array
CAT = 'sentence_pair'
SETS = {'snli': 'test', 'mrpc': 'test', 'stsb': 'validation'}
H = 1 << 22
def h(s): return zlib.crc32(s.encode('utf-8', 'ignore')) & (H - 1)
def tok(s): return re.findall(r"\d+(?:[.,]\d+)*|\w+|[^\w\s]", s.lower())
def stem(w):
    for suf in ('ing', 'ed', 'es', 's'):
        if len(w) > len(suf) + 2 and w.endswith(suf): return w[:-len(suf)]
    return w

def get(ds):
    split = SETS[ds]
    def read(sp_):
        rows = load(CAT, ds, sp_)
        if ds == 'snli': rows = [r for r in rows if r['label'] != -1]
        a, b = ('premise', 'hypothesis') if ds == 'snli' else ('sentence1', 'sentence2')
        return [(r[a], r[b]) for r in rows], np.array([r['label'] for r in rows])
    return (*read('train'), *read(split), split)

def evaluate(ds, gold, out):
    if ds == 'stsb':
        from scipy.stats import pearsonr, spearmanr
        p, s = pearsonr(out, gold)[0], spearmanr(out, gold)[0]
        return {'avg_corr': 50 * (p + s), 'pearson': 100 * p, 'spearman': 100 * s}
    m = {'accuracy': 100 * (out == gold).mean()}
    if ds == 'mrpc':
        from sklearn.metrics import f1_score
        m['f1'] = 100 * f1_score(gold, out)
    return m

def overlap(a, b):
    A, B = set(a), set(b); I = len(A & B)
    return [I / (len(A) + 1e-9), I / (len(B) + 1e-9), I / (len(A | B) + 1e-9)]

def basic(a, b):
    ta, tb = tok(a), tok(b)
    return overlap(ta, tb) + overlap([stem(w) for w in ta], [stem(w) for w in tb]) + [
        abs(len(ta) - len(tb)) / 10, len(ta) / 20, len(tb) / 20, min(len(ta), len(tb)) / (max(len(ta), len(tb)) + 1e-9), 1.0]

def dense_ridge(X, y, Xe, alpha=1.0):
    mu = X.mean(0); sd = X.std(0) + 1e-6
    X = (X - mu) / sd; Xe = (Xe - mu) / sd
    Y = y - y.mean(0)
    W = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)
    return Xe @ W + y.mean(0)

def csr(rows_iter):
    ind, val, ptr = array.array('i'), array.array('f'), array.array('q', [0])
    for feats in rows_iter:
        for k, v in feats: ind.append(h(k)); val.append(v)
        ptr.append(len(ind))
    return sp.csr_matrix((np.frombuffer(val, np.float32), np.frombuffer(ind, np.int32), np.frombuffer(ptr, np.int64)), shape=(len(ptr) - 1, H))

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        xtr, ytr, xev, yev, split = get(ds)
        if ds == 'snli':
            def f(pair):
                tb = tok(pair[1])
                return [('d%d' % i, v) for i, v in enumerate(basic(*pair))] + [('h=' + w, 1.0) for w in set(tb)]
            W = ridge(csr(map(f, xtr)), np.eye(3)[ytr], alpha=3.0)
            out = (csr(map(f, xev)) @ W).argmax(1)
        else:
            X = np.array([basic(*p) for p in xtr]); Xe = np.array([basic(*p) for p in xev])
            s = dense_ridge(X, ytr.astype(float), Xe)
            out = np.clip(s, 0, 5) if ds == 'stsb' else (s > 0.5).astype(int)
        save(1, CAT, ds, 'Ridge on word-overlap/length features' + (' + hypothesis bag of words' if ds == 'snli' else ''),
             split, len(ytr), len(yev), evaluate(ds, yev, out), t0)

if __name__ == '__main__':
    main()
