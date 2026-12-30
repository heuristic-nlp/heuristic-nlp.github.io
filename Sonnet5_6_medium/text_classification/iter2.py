from iter1 import *
from sklearn.feature_extraction.text import TfidfVectorizer

def feats(xtr, xev, wr=(1, 2), cr=(3, 5), mindf=2):
    out = []
    for v in (TfidfVectorizer(ngram_range=wr, sublinear_tf=True, min_df=mindf, token_pattern=r"\w+|[^\w\s]", dtype=np.float32),
              TfidfVectorizer(analyzer='char_wb', ngram_range=cr, sublinear_tf=True, min_df=max(3, mindf), dtype=np.float32)):
        out.append((v.fit_transform(xtr), v.transform(xev)))
    return out

def nbridge(X, y, Xe, alpha=1.0, power=1.0):
    """One-vs-rest ridge on features rescaled by |naive Bayes log-count ratio|^power."""
    K = y.max() + 1
    B = (X > 0).astype(np.float32)
    S = np.zeros((Xe.shape[0], K), np.float32)
    tot = np.asarray(B.sum(0)).ravel()
    for k in range(K):
        if K == 2 and k == 0: continue
        p = np.asarray(B[y == k].sum(0)).ravel() + 1.0
        q = tot - (p - 1.0) + 1.0
        r = np.abs(np.log(p / p.sum()) - np.log(q / q.sum())) ** power
        R = sp.diags(r.astype(np.float32))
        one = sp.csr_matrix(np.ones((X.shape[0], 1), np.float32))
        one_e = sp.csr_matrix(np.ones((Xe.shape[0], 1), np.float32))
        Xs = sp.hstack([X @ R, one]).tocsr(); Xes = sp.hstack([Xe @ R, one_e]).tocsr()
        w = ridge(Xs, np.where(y == k, 1.0, -1.0), alpha=alpha)
        S[:, k] = Xes @ w[:, 0]
    if K == 2: S[:, 0] = -S[:, 1]
    return S

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        xtr, ytr, xev, yev, split = get(ds)
        (W, We), (C, Ce) = feats(xtr, xev)
        X = sp.hstack([W, C]).tocsr(); Xe = sp.hstack([We, Ce]).tocsr()
        pred = nbridge(X, ytr, Xe, alpha=1.0, power=0.5).argmax(1)
        save(2, CAT, ds, 'TF-IDF word 1-2 + char 3-5 grams, NB log-ratio scaling, one-vs-rest ridge (closed-form Cholesky)', split,
             len(ytr), len(yev), {'accuracy': 100 * (pred == yev).mean()}, t0)

if __name__ == '__main__':
    main()
