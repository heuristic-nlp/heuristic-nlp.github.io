from iter1 import *
from iter2 import h, matrix, onehot, decode, tune, H
def top_svd(P, k):
    """Truncated SVD via a direct symmetric eigendecomposition of P'P."""
    from scipy.linalg import eigh
    G = (P.T @ P).toarray()
    w, V = eigh(G, subset_by_index=[G.shape[0] - k, G.shape[0] - 1], overwrite_a=True, check_finite=False)
    s = np.sqrt(np.maximum(w, 1e-12))
    return (P @ V) / s, s
from sklearn.cluster import KMeans

def clusters(sents, ks=(64, 256, 800)):
    """Word classes from PPMI context co-occurrence + truncated SVD + k-means, training tokens only."""
    cnt = collections.Counter(w.lower() for x in sents for w in x)
    V = {w: i for i, (w, c) in enumerate(cnt.most_common(20000)) if c >= 2}
    C = 2000; rows = []; cols = []
    for x in sents:
        ids = [V.get(w.lower(), -1) for w in x]
        for i, a in enumerate(ids):
            if a < 0: continue
            for o, d in enumerate((-2, -1, 1, 2)):
                j = i + d
                b = C if not 0 <= j < len(ids) else ids[j]
                if 0 <= b <= C: rows.append(a); cols.append(o * (C + 1) + b)
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(V), 4 * (C + 1)))
    tot = M.sum(); r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel() ** 0.75
    M = M.tocoo()
    val = np.maximum(0, np.log(M.data * c.sum() / (r[M.row] * c[M.col] + 1e-12)))
    P = sp.csr_matrix((val, (M.row, M.col)), shape=M.shape)
    U, s = top_svd(P, min(100, len(V) - 1))
    Z = U * np.sqrt(s); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    words = list(V)
    out = []
    for k in ks:
        lab = KMeans(min(k, len(V) // 3), random_state=0, n_init=1, max_iter=50).fit_predict(Z)
        out.append(dict(zip(words, lab)))
    return out

def gazetteer(data):
    g = collections.defaultdict(set); wt = collections.defaultdict(collections.Counter)
    for x, y in data:
        for w, t in zip(x, y): wt[w.lower()][t] += 1
        i = 0
        while i < len(x):
            if y[i].startswith('B-'):
                j = i + 1
                while j < len(x) and y[j] == 'I-' + y[i][2:]: j += 1
                g[tuple(w.lower() for w in x[i:j])].add(y[i][2:]); i = j
            else: i += 1
    return g, wt

def lex_extra(sents, cl, gaz):
    g, wt = gaz
    def extra(k):
        x = sents[k]; low = [w.lower() for w in x]; n = len(x)
        hit = [[] for _ in x]
        for i in range(n):
            for L in range(1, 6):
                if i + L > n: break
                for t in g.get(tuple(low[i:i + L]), ()):
                    for j in range(i, i + L): hit[j].append(('B' if j == i else 'I') + t + str(min(L, 3)))
        def f(_, i):
            out = []
            for o in (-1, 0, 1):
                j = i + o
                if 0 <= j < n:
                    for ci, m in enumerate(cl):
                        c = m.get(low[j])
                        if c is not None: out.append('c%d_%d=%d' % (ci, o, c))
                    for t in hit[j]: out.append('g%d=%s' % (o, t))
                    c = wt.get(low[j])
                    if c:
                        tot = sum(c.values())
                        for t, v in c.items():
                            if v / tot > 0.1: out.append('t%d=%s%d' % (o, t, int(3 * v / tot)))
                    else: out.append('unk%d' % o)
            if len(cl) > 1 and i > 0 and i + 1 < n:
                out.append('cc=%s|%s' % (cl[1].get(low[i - 1]), cl[1].get(low[i + 1])))
            return out
        return f
    return extra

def folds(data, k=5):
    return [[i for i in range(len(data)) if i % k == f] for f in range(k)]

def stage1(train, other, cl):
    """Returns out-of-fold scores for train and full-model scores for `other`."""
    tags = sorted({t for _, y in train for t in y})
    n = [len(x) for x, _ in train]; off = np.concatenate([[0], np.cumsum(n)])
    S = np.zeros((off[-1], len(tags)), np.float32)
    Xs = [None] * len(train)
    parts = []
    for fold in folds(train):
        held = set(fold)
        gz = gazetteer([d for i, d in enumerate(train) if i not in held])
        sents = [train[i][0] for i in fold]
        parts.append(matrix(sents, lex_extra(sents, cl, gz)))
    for f, fold in enumerate(folds(train)):
        X = sp.vstack([parts[g] for g in range(5) if g != f]).tocsr()
        Y = onehot([train[i] for g, fd in enumerate(folds(train)) if g != f for i in fd], tags)
        W = ridge(X, Y, alpha=2.0)
        P = parts[f] @ W; p = 0
        for i in folds(train)[f]:
            S[off[i]:off[i + 1]] = P[p:p + n[i]]; p += n[i]
    Y = onehot([train[i] for fd in folds(train) for i in fd], tags)
    W = ridge(sp.vstack(parts).tocsr(), Y, alpha=2.0)
    Xo = matrix([x for x, _ in other], lex_extra([x for x, _ in other], cl, gazetteer(train)))
    return S, Xo @ W, parts, Xo, tags

def stack_feats(S, sents, tags):
    top = S.argmax(1); rows, cols, val = [], [], []; p = 0; r = 0
    T = len(tags)
    for x in sents:
        n = len(x); low = [w.lower() for w in x]
        same = collections.defaultdict(list)
        for i in range(n): same[low[i]].append(i)
        for i in range(n):
            keys = []
            for o in (-2, -1, 1, 2):
                j = i + o
                t = tags[top[p + j]] if 0 <= j < n else '<s>'
                keys.append(('y%d=%s' % (o, t), 1.0))
            keys.append(('yy=%s|%s' % (keys[1][0], keys[2][0]), 1.0))
            keys.append(('cur=%s|%s' % (tags[top[p + i]], low[i]), 1.0))
            for o in (-1, 0, 1):
                if 0 <= i + o < n:
                    for t in range(T): keys.append(('s%d_%d' % (o, t), float(S[p + i + o, t]) * 3))
            avg = S[[p + j for j in same[low[i]]]].max(0)
            for t in range(T): keys.append(('m%d' % t, float(avg[t])))
            for k, v in keys: rows.append(r); cols.append(h('st:' + k)); val.append(v)
            r += 1
        p += n
    return sp.csr_matrix((np.array(val, np.float32), (rows, cols)), shape=(r, H))

def pipeline(train, other, cl):
    S, So, parts, Xo, tags = stage1(train, other, cl)
    order = [i for fd in folds(train) for i in fd]
    sents = [x for x, _ in train]
    F = stack_feats(S, sents, tags)
    off = np.concatenate([[0], np.cumsum([len(x) for x in sents])])
    perm = np.concatenate([np.arange(off[i], off[i + 1]) for i in order])
    X = (sp.vstack(parts).tocsr() + F[perm]).tocsr()
    W = ridge(X, onehot([train[i] for i in order], tags), alpha=3.0)
    S2 = (Xo + stack_feats(So, [x for x, _ in other], tags)) @ W
    return 0.7 * S2 + 0.3 * So, tags

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        tr, ev = get(ds)
        order = list(range(len(tr))); random.Random(0).shuffle(order)
        nd = len(tr) // 10
        dv = [tr[i] for i in order[:nd]]; fit = [tr[i] for i in order[nd:]]
        S, tags = pipeline(fit, dv, clusters([x for x, _ in fit]))
        A, A0 = transitions(fit, tags)
        best = tune(ds, S, dv, tags, A, A0); print(ds, 'dev', best, flush=True)
        S, tags = pipeline(tr, ev, clusters([x for x, _ in tr]))
        A, A0 = transitions(tr, tags)
        pred = decode(S, [x for x, _ in ev], A, A0, *best[1:], tags)
        save(3, CAT, ds, 'Two-stage stacked ridge: train-only PPMI-SVD word classes, jackknifed gazetteer/tag-dictionary features, stage-2 neighbor predictions; Viterbi tuned on train-dev',
             'test', len(tr), len(ev), evaluate(ds, [y for _, y in ev], pred), t0)

if __name__ == '__main__':
    main()
