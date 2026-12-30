from iter1 import *
from iter2 import *
def top_svd(P, k):
    """Truncated SVD via a direct symmetric eigendecomposition of P'P."""
    from scipy.linalg import eigh
    G = (P.T @ P).toarray()
    w, V = eigh(G, subset_by_index=[G.shape[0] - k, G.shape[0] - 1], overwrite_a=True, check_finite=False)
    s = np.sqrt(np.maximum(w, 1e-12))
    return (P @ V) / s, s
from sklearn.ensemble import ExtraTreesRegressor

class Vectors:
    """PPMI-SVD word vectors from training sentences only."""
    def __init__(self, pairs, dim=100):
        sents = list({s for p in pairs for s in p})
        S = [[stem(w) for w in tok(s)] for s in sents]
        cnt = collections.Counter(w for s in S for w in s)
        self.V = {w: i for i, (w, c) in enumerate(cnt.most_common(12000)) if c >= 2}
        rows, cols, val = [], [], []
        for s in S:
            ids = [self.V[w] for w in s if w in self.V]
            for i, a in enumerate(ids):
                for j in range(max(0, i - 4), min(len(ids), i + 5)):
                    if i != j: rows.append(a); cols.append(ids[j]); val.append(1.0 / abs(i - j))
        n = len(self.V)
        M = sp.csr_matrix((val, (rows, cols)), shape=(n, n))
        r = np.asarray(M.sum(1)).ravel(); c = r ** 0.75; M = M.tocoo()
        v = np.maximum(0, np.log(M.data * c.sum() / (r[M.row] * c[M.col] + 1e-12)))
        U, sg = top_svd(sp.csr_matrix((v, (M.row, M.col)), shape=(n, n)), min(dim, n - 1))
        Z = U * np.sqrt(sg); self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    def feats(self, a, b, st):
        f = []
        A = [stem(w) for w in tok(a)]; B = [stem(w) for w in tok(b)]
        def mat(S):
            return np.array([self.Z[self.V[w]] if w in self.V else np.zeros(self.Z.shape[1]) for w in S] or [np.zeros(self.Z.shape[1])])
        MA, MB = mat(A), mat(B)
        sim = MA @ MB.T
        if A and B: sim[np.equal.outer(np.array(A), np.array(B))] = 1.0
        wa = np.array([st.w(w) for w in A] or [1.0]); wb = np.array([st.w(w) for w in B] or [1.0])
        for best, w in ((sim.max(1), wa), (sim.max(0), wb)):
            f += [float(best @ w / (w.sum() + 1e-9)), float(best.min()), float(best.mean()), float((best < 0.4).sum()) / 5]
        va = (MA * wa[:, None]).sum(0); vb = (MB * wb[:, None]).sum(0)
        f.append(float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9)))
        f.append(float(np.abs(va / (wa.sum() + 1e-9) - vb / (wb.sum() + 1e-9)).sum()) / 10)
        return f

def crossfit(pairs, labels, ds, build):
    """Features of each training pair use alignment tables fitted on the other folds (no self-label leakage)."""
    fd = folds(len(pairs)); parts = []
    for f in fd:
        keep = np.ones(len(pairs), bool); keep[f] = False
        st_f = Stats([pairs[i] for i in np.flatnonzero(keep)], labels[keep], ds)
        parts.append(build([pairs[i] for i in f], st_f))
    order = np.argsort(np.concatenate(fd))
    X = sp.vstack(parts).tocsr() if sp.issparse(parts[0]) else np.concatenate(parts)
    return X[order]

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        xtr, ytr, xev, yev, split = get(ds)
        st = Stats(xtr, ytr, ds); vec = Vectors(xtr)
        if ds == 'snli':
            def build(pairs, st):
                def extra(p):
                    a = [stem(w) for w in tok(p[0])]; b = [stem(w) for w in tok(p[1])]
                    out = []
                    for q in b:
                        if q in a or q not in vec.V or not a: continue
                        s = [vec.Z[vec.V[q]] @ vec.Z[vec.V[x]] if x in vec.V else -1 for x in a]
                        j = int(np.argmax(s))
                        out += [('al=%s|%s' % (a[j], q), 1.0), ('als=%d' % int(max(0, s[j]) * 8), 0.5)]
                    out += [('h3=%s_%s_%s' % t, 0.7) for t in zip(b, b[1:], b[2:])]
                    return out
                V = np.array([vec.feats(a, b, st) for a, b in pairs], np.float32)
                return sp.hstack([snli_matrix(pairs, st), csr(extra(p) for p in pairs), sp.csr_matrix(V)]).tocsr()
            idx = np.random.RandomState(0).permutation(len(ytr)); dv, fit = idx[:10000], idx[10000:]
            X = crossfit(xtr, ytr, ds, build); Y = np.eye(3)[ytr]
            best = None
            Xf = X[fit[:100000]]; Xd = X[dv]
            for alpha in (8.0, 25.0):
                Sd = Xd @ ridge(Xf, Y[fit[:100000]], alpha=alpha)
                for bias in (0.0,):
                    acc = (Sd.argmax(1) == ytr[dv]).mean()
                    if best is None or acc > best[0]: best = (acc, alpha)
            print('snli dev', best, flush=True)
            W = ridge(X, Y, alpha=best[1])
            out = (build(xev, st) @ W).argmax(1)
            method = f'Lexicalized cross features + vector-aligned word pairs (train PPMI-SVD) + IBM1/overlap features, ridge (closed-form Cholesky), train-dev alpha={best[1]}'
        else:
            def build(pairs, st): return np.array([dense(a, b, st) + vec.feats(a, b, st) for a, b in pairs])
            X = crossfit(xtr, ytr, ds, build); Xe = build(xev, st); y = ytr.astype(float)
            def models(Xa, ya, Xb, g, lam):
                k = krr(Xa, ya, Xb, g, lam)
                t = ExtraTreesRegressor(600, min_samples_leaf=2, max_features=0.5, random_state=0, n_jobs=8).fit(Xa, ya).predict(Xb)
                r = dense_ridge(Xa, ya, Xb, 3.0)
                return np.stack([k, t, r])
            P = {}
            for g in (0.002, 0.005, 0.015):
                for lam in (0.2, 0.8, 2.0):
                    pr = np.zeros((3, len(y)))
                    for fd in folds(len(y)):
                        m = np.ones(len(y), bool); m[fd] = False
                        pr[:, fd] = models(X[m], y[m], X[fd], g, lam)
                    P[g, lam] = pr
            best = None
            for (g, lam), pr in P.items():
                for wk in np.arange(0, 1.01, 0.2):
                    for wt in np.arange(0, 1.01 - wk, 0.2):
                        s = wk * pr[0] + wt * pr[1] + (1 - wk - wt) * pr[2]
                        for th in ([None] if ds == 'stsb' else np.arange(0.4, 0.61, 0.02)):
                            sc = cv_score(ds, ytr, s) if th is None else 100 * ((s > th) == ytr).mean()
                            if best is None or sc > best[0]: best = (sc, g, lam, wk, wt, th)
            _, g, lam, wk, wt, th = best
            print(ds, 'cv', best, flush=True)
            pr = models(X, y, Xe, g, lam)
            s = wk * pr[0] + wt * pr[1] + (1 - wk - wt) * pr[2]
            out = np.clip(s, 0, 5) if ds == 'stsb' else (s > th).astype(int)
            method = f'Blend of RBF kernel ridge, ExtraTrees and linear ridge on similarity/alignment/PPMI-SVD features; 5-fold train CV (g={g}, lam={lam}, w={wk:.1f}/{wt:.1f}, th={th})'
        save(3, CAT, ds, method, split, len(ytr), len(yev), evaluate(ds, yev, out), t0)

if __name__ == '__main__':
    main()
