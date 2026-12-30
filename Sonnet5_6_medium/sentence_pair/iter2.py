from iter1 import *
import zlib, difflib
NEG = {'no', 'not', 'nobody', 'nothing', 'never', 'none', "t", 'without'}

class Stats:
    """IDF and IBM Model 1 word-association tables fitted on training pairs only."""
    def __init__(self, pairs, labels, ds):
        docs = [tok(s) for p in pairs for s in p]
        df = collections.Counter(w for d in docs for w in set(d))
        self.N = len(docs); self.idf = {w: math.log(self.N / c) for w, c in df.items()}
        self.t = {}
        pos = [p for p, l in zip(pairs, labels) if (l == 0 if ds == 'snli' else l == 1 if ds == 'mrpc' else l >= 3)]
        if ds == 'snli': pos = pos[:80000]
        data = [([stem(w) for w in tok(a)], [stem(w) for w in tok(b)]) for a, b in pos]
        data += [(b, a) for a, b in data] if ds != 'snli' else []
        t = collections.defaultdict(lambda: 1.0)
        for _ in range(4):
            c = collections.defaultdict(float); tot = collections.defaultdict(float)
            for a, b in data:
                for w in b:
                    ps = [t[(w, v)] for v in a]; z = sum(ps) + 1e-12
                    for v, p in zip(a, ps): c[(w, v)] += p / z; tot[v] += p / z
            t = collections.defaultdict(float, {k: v / tot[k[1]] for k, v in c.items()})
        self.t = dict(t)
    def w(self, x): return self.idf.get(x, math.log(self.N))

def dense(a, b, st):
    ta, tb = tok(a), tok(b); sa = [stem(w) for w in ta]; sb = [stem(w) for w in tb]
    f = basic(a, b)
    for n in (2, 3):
        f += overlap(list(zip(*[sa[i:] for i in range(n)])), list(zip(*[sb[i:] for i in range(n)])))
    for n in (3, 4, 5):
        f += overlap([a.lower()[i:i + n] for i in range(len(a))], [b.lower()[i:i + n] for i in range(len(b))])
    A, B = set(sa), set(sb)
    wa = sum(st.w(w) for w in A) + 1e-9; wb = sum(st.w(w) for w in B) + 1e-9; wi = sum(st.w(w) for w in A & B)
    f += [wi / wa, wi / wb, wi / (wa + wb - wi), max([st.w(w) for w in A - B] or [0]) / 10, max([st.w(w) for w in B - A] or [0]) / 10,
          sum(st.w(w) for w in A - B) / 30, sum(st.w(w) for w in B - A) / 30]
    ca = collections.Counter(sa); cb = collections.Counter(sb)
    dot = sum(ca[w] * cb[w] * st.w(w) ** 2 for w in ca)
    f.append(dot / (math.sqrt(sum((v * st.w(w)) ** 2 for w, v in ca.items()) * sum((v * st.w(w)) ** 2 for w, v in cb.items())) + 1e-9))
    na = {w for w in ta if w[0].isdigit()}; nb = {w for w in tb if w[0].isdigit()}
    f += [len(na ^ nb) / 3, float(bool(na) and bool(nb) and not na & nb), float(na == nb),
          float(bool(NEG & set(ta)) != bool(NEG & set(tb)))]
    sm = difflib.SequenceMatcher(None, sa, sb, autojunk=False)
    m = sm.get_matching_blocks()
    f += [sm.ratio(), max(x.size for x in m) / (min(len(sa), len(sb)) + 1e-9)]
    ea = len(zlib.compress(a.lower().encode())); eb = len(zlib.compress(b.lower().encode()))
    eab = len(zlib.compress((a + ' ' + b).lower().encode()))
    f.append((eab - min(ea, eb)) / max(ea, eb))
    for x, y in ((sa, sb), (sb, sa)):
        best = [max([1.0 if u == v else st.t.get((v, u), 0.0) for u in x] or [0]) for v in y]
        ws = [st.w(v) for v in y]
        f += [sum(best) / (len(best) + 1e-9), min(best or [0]), sum(p * q for p, q in zip(best, ws)) / (sum(ws) + 1e-9)]
    return f

def crosses(pair, st):
    a, b = tok(pair[0]), tok(pair[1])
    sa = set(a); A = {stem(w) for w in a}
    f = [('h=' + w, 1.0) for w in set(b)] + [('hb=%s_%s' % x, 1.0) for x in set(zip(['<s>'] + b, b + ['</s>']))]
    ua = [w for w in sa if stem(w) not in {stem(x) for x in b}]
    ub = [w for w in set(b) if stem(w) not in A]
    norm = 1.0 / math.sqrt(len(set(b)) + 1)
    f += [('x=%s|%s' % (p, q), norm) for p in sa for q in set(b) if st.w(p) > 1 and st.w(q) > 1]
    f += [('un=' + w, 1.0) for w in ub] + [('ux=%s|%s' % (p, q), 0.7) for p in ua for q in ub]
    pb = set(zip(a, a[1:]))
    f += [('bx=%s_%s|%s' % (p[0], p[1], q), 0.3) for q in ub for p in pb if len(ub) <= 4]
    f.append(('nun=%d' % min(len(ub), 5), 1.0))
    return f

def snli_matrix(pairs, st):
    X = csr(crosses(p, st) for p in pairs)
    D = np.array([dense(a, b, st) for a, b in pairs], np.float32)
    return sp.hstack([X, sp.csr_matrix(D)]).tocsr()

def rbf(A, B, g):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T
    return np.exp(-g * np.maximum(d, 0))

def krr(X, y, Xe, g, lam):
    mu = X.mean(0); sd = X.std(0) + 1e-6
    A = (X - mu) / sd; B = np.clip((Xe - mu) / sd, -6, 6); A = np.clip(A, -6, 6)
    al = np.linalg.solve(rbf(A, A, g) + lam * np.eye(len(A)), y - y.mean())
    return rbf(B, A, g) @ al + y.mean()

def folds(n, k=5):
    idx = np.random.RandomState(0).permutation(n)
    return [idx[i::k] for i in range(k)]

def cv_score(ds, y, pred):
    if ds == 'stsb': return evaluate(ds, y, pred)['avg_corr']
    return 100 * ((pred > 0.5) == y).mean()

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        xtr, ytr, xev, yev, split = get(ds)
        st = Stats(xtr, ytr, ds)
        if ds == 'snli':
            W = ridge(snli_matrix(xtr, st), np.eye(3)[ytr], alpha=8.0)
            out = (snli_matrix(xev, st) @ W).argmax(1)
            method = 'Hashed cross-unigram/bigram lexicalized features + overlap/IBM1 dense features, ridge (closed-form Cholesky)'
        else:
            X = np.array([dense(a, b, st) for a, b in xtr]); Xe = np.array([dense(a, b, st) for a, b in xev])
            y = ytr.astype(float); best = None
            for g in (0.003, 0.01, 0.03):
                for lam in (0.1, 0.5, 2.0):
                    pr = np.zeros(len(y))
                    for fd in folds(len(y)):
                        m = np.ones(len(y), bool); m[fd] = False
                        pr[fd] = krr(X[m], y[m], X[fd], g, lam)
                    sc = cv_score(ds, ytr, pr)
                    if best is None or sc > best[0]: best = (sc, g, lam)
            s = krr(X, y, Xe, *best[1:])
            out = np.clip(s, 0, 5) if ds == 'stsb' else (s > 0.5).astype(int)
            method = f'Similarity/alignment features + RBF kernel ridge; 5-fold train CV gamma={best[1]} lambda={best[2]}'
        save(2, CAT, ds, method, split, len(ytr), len(yev), evaluate(ds, yev, out), t0)

if __name__ == '__main__':
    main()
