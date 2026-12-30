from iter1 import *
from iter2 import feats, nbridge
NEG = re.compile(r"^(not|no|never|n't|nothing|hardly|without|neither|nor|cannot)$")

def negate(s):
    out, neg = [], 0
    for t in re.findall(r"n't|\w+(?=n't)|\w+|[^\w\s]", s.lower()):
        if NEG.match(t): neg = 4; out.append(t); continue
        if not t[0].isalnum(): neg = 0
        out.append(('NOT_' + t) if neg else t); neg = max(0, neg - 1)
    return ' '.join(out)

def build(xtr, xev):
    (W, We), (C, Ce) = feats(xtr, xev, wr=(1, 3), cr=(2, 6))
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"\S+", lowercase=False, dtype=np.float32)
    N = v.fit_transform([negate(s) for s in xtr]); Ne = v.transform([negate(s) for s in xev])
    return (W, C, N), (We, Ce, Ne)

def shared_nbridge(X, y, Xe, alpha, power):
    """One solve for all classes: columns rescaled by the largest |NB log-count ratio| over classes."""
    if y.max() == 1: return nbridge(X, y, Xe, alpha=alpha, power=power)
    B = (X > 0).astype(np.float32)
    C = np.vstack([np.asarray(B[y == k].sum(0)).ravel() for k in range(y.max() + 1)])
    tot = C.sum(0)
    r = np.zeros(X.shape[1])
    for k in range(len(C)):
        p = C[k] + 1.0; q = tot - C[k] + 1.0
        r = np.maximum(r, np.abs(np.log(p / p.sum()) - np.log(q / q.sum())))
    R = sp.diags((r ** power).astype(np.float32))
    one = lambda n: sp.csr_matrix(np.ones((n, 1), np.float32))
    W = ridge(sp.hstack([X @ R, one(X.shape[0])]).tocsr(), np.where(y[:, None] == np.arange(len(C)), 1.0, -1.0), alpha=alpha)
    return sp.hstack([Xe @ R, one(Xe.shape[0])]).tocsr() @ W

def scores(parts, parts_e, y, Xc, Xce, alpha, power, cw):
    mul = (1.0, cw, 1.0)
    X = sp.hstack([m * p for m, p in zip(mul, parts)]).tocsr()
    Xe = sp.hstack([m * p for m, p in zip(mul, parts_e)]).tocsr()
    S = shared_nbridge(X, y, Xe, alpha, power)
    W, pri = nb_fit(Xc, y, 0.3)
    L = Xce @ W.T + pri
    L = L - L.mean(1, keepdims=True)
    L /= (np.abs(L).mean() + 1e-9)
    S = S / (np.abs(S).mean() + 1e-9)
    return S, L

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        xtr, ytr, xev, yev, split = get(ds)
        idx = np.random.RandomState(0).permutation(len(ytr))
        nd = min(len(ytr) // 8, 8000); dv, fit = idx[:nd], idx[nd:]
        fit = fit[:24000]
        a = [xtr[i] for i in fit]; b = [xtr[i] for i in dv]
        def counts(p, q):
            v = CountVectorizer(ngram_range=(1, 3), binary=True, token_pattern=r"\S+", lowercase=False, min_df=2)
            return v.fit_transform([negate(s) for s in p]), v.transform([negate(s) for s in q])
        P, Pe = build(a, b); Xc, Xce = counts(a, b)
        best = (-1,)
        def trial(alpha, power, cw):
            nonlocal best
            S, L = scores(P, Pe, ytr[fit], Xc, Xce, alpha, power, cw)
            for g in (0, 0.1, 0.25, 0.5):
                acc = ((S + g * L).argmax(1) == ytr[dv]).mean()
                if acc > best[0]: best = (acc, alpha, power, cw, g)
        for alpha in (0.3, 1.0, 3.0): trial(alpha, 0.5, 1.0)
        al = best[1]
        for power in (0.0, 0.25, 1.0): trial(al, power, 1.0)
        al, pw = best[1], best[2]
        for cw in (0.5, 2.0): trial(al, pw, cw)
        _, alpha, power, cw, g = best
        print(ds, 'dev', best, flush=True)
        P, Pe = build(xtr, xev); Xc, Xce = counts(xtr, xev)
        S, L = scores(P, Pe, ytr, Xc, Xce, alpha, power, cw)
        pred = (S + g * L).argmax(1)
        save(3, CAT, ds, f'word 1-3 + char 2-6 + negation-scope TF-IDF, NB-scaled ridge blended with NB; train-dev tuned alpha={alpha} power={power} charw={cw} nb={g}',
             split, len(ytr), len(yev), {'accuracy': 100 * (pred == yev).mean()}, t0)

if __name__ == '__main__':
    main()
