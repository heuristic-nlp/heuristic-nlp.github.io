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

CAT = 'sequence_labeling'
SETS = ['conll2003', 'ud_ewt_pos', 'wnut17']

def get(ds):
    def read(split):
        rows = load(CAT, ds, split)
        if ds == 'ud_ewt_pos':
            return [(r['tokens'], r['upos']) for r in rows if r['tokens']]
        names = meta(CAT, ds)['label_schemas']['ner_tags']['names']
        return [(r['tokens'], [names[t] for t in r['ner_tags']]) for r in rows if r['tokens']]
    return read('train'), read('test')

def shape(w):
    s = re.sub(r'[A-Z]', 'X', w); s = re.sub(r'[a-z]', 'x', s); s = re.sub(r'[0-9]', 'd', s)
    return re.sub(r'(.)\1+', r'\1\1', s)

def evaluate(ds, gold, pred):
    acc = 100 * sum(a == b for g, p in zip(gold, pred) for a, b in zip(g, p)) / sum(map(len, gold))
    if ds == 'ud_ewt_pos': return {'token_accuracy': acc}
    from seqeval.metrics import f1_score
    return {'entity_f1': 100 * f1_score(gold, pred), 'token_accuracy': acc}

def allowed(tags):
    T = len(tags)
    A = np.zeros((T, T)); start = np.zeros(T)
    for j, b in enumerate(tags):
        if b.startswith('I-'):
            start[j] = -1e9
            for i, a in enumerate(tags):
                if a[2:] != b[2:] or a == 'O': A[i, j] = -1e9
    return A, start

def transitions(data, tags, k=0.1):
    ix = {t: i for i, t in enumerate(tags)}
    C = np.full((len(tags), len(tags)), k); S = np.full(len(tags), k)
    for _, y in data:
        S[ix[y[0]]] += 1
        for a, b in zip(y, y[1:]): C[ix[a], ix[b]] += 1
    A, s0 = allowed(tags)
    return np.log(C / C.sum(1, keepdims=True)) + A, np.log(S / S.sum()) + s0

def viterbi(E, A, S):
    n, T = E.shape
    d = S + E[0]; bp = np.zeros((n, T), int)
    for i in range(1, n):
        M = d[:, None] + A
        bp[i] = M.argmax(0); d = M.max(0) + E[i]
    path = [int(d.argmax())]
    for i in range(n - 1, 0, -1): path.append(int(bp[i, path[-1]]))
    return path[::-1]

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        tr, ev = get(ds)
        tags = sorted({t for _, y in tr for t in y}); ix = {t: i for i, t in enumerate(tags)}; T = len(tags)
        word = collections.defaultdict(lambda: np.zeros(T))
        for x, y in tr:
            for w, t in zip(x, y): word[w][ix[t]] += 1
        pri = sum(word.values()); pri = pri / pri.sum()
        suf = [collections.defaultdict(lambda: np.zeros(T)) for _ in range(5)]
        for w, c in word.items():
            if c.sum() <= 5:
                cap = w[:1].isupper()
                for L in range(5): suf[L][(cap, w[-L:] if L else '')] += c
        def emit(w):
            if w in word:
                c = word[w]; post = (c + 0.01 * pri) / (c.sum() + 0.01)
            else:
                post = pri.copy(); cap = w[:1].isupper()
                for L in range(5):
                    c = suf[L].get((cap, w[-L:] if L else ''))
                    if c is not None: post = (c + 1.0 * post) / (c.sum() + 1.0)
            return np.log(post + 1e-12) - np.log(pri)
        A, S = transitions(tr, tags)
        pred = [[tags[i] for i in viterbi(np.vstack([emit(w) for w in x]), A, S)] for x, _ in ev]
        save(1, CAT, ds, 'Bigram HMM, suffix/capitalization backoff for rare words, Viterbi', 'test', len(tr), len(ev),
             evaluate(ds, [y for _, y in ev], pred), t0)

if __name__ == '__main__':
    main()
