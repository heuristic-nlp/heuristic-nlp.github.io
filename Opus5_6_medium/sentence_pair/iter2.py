"""Iter 2: SNLI = closed-form ridge on selected lexical/cross features; MRPC/STS-B = random forest + RBF kernel ridge on rich similarity features."""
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
import numpy as np, scipy.sparse as sp, difflib
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import f1_score
# ---------- parallel sparse Gram matrices (C++ via ctypes) ----------
import ctypes, subprocess, tempfile, numpy as np, scipy.sparse as sp
_SRC = r'''
#include <algorithm>
#include <omp.h>
typedef long long L;
extern "C" void xxt(L n,const int*p,const int*c,const float*v,const int*tp,const int*tr,const float*tv,L m,float*G){
 #pragma omp parallel for schedule(dynamic,64)
 for(L i=0;i<n;i++){float*g=G+i*m;std::fill(g,g+m,0.f);for(int a=p[i];a<p[i+1];a++){float x=v[a];int f=c[a];for(int b=tp[f];b<tp[f+1];b++)g[tr[b]]+=x*tv[b];}}}
'''
_d = tempfile.mkdtemp(); open(_d + '/g.cpp', 'w').write(_SRC)
subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', _d + '/g.so', _d + '/g.cpp']); _lib = ctypes.CDLL(_d + '/g.so')
def gram(A, B):
    """Dense float32 A @ B.T (rows in parallel, through the inverted index of B)."""
    A, T = A.tocsr().astype(np.float32), B.tocsc().astype(np.float32); G = np.empty((A.shape[0], B.shape[0]), np.float32); q = lambda x, t: x.astype(t, copy=False).ctypes.data_as(ctypes.c_void_p)
    k = [np.ascontiguousarray(x, np.int32) for x in (A.indptr, A.indices, T.indptr, T.indices)]
    _lib.xxt(ctypes.c_longlong(A.shape[0]), q(k[0], np.int32), q(k[1], np.int32), q(A.data, np.float32), q(k[2], np.int32), q(k[3], np.int32), q(T.data, np.float32), ctypes.c_longlong(B.shape[0]), G.ctypes.data_as(ctypes.c_void_p)); return G
CAT = 'sentence_pair'
C = collections.Counter
tok = lambda s: re.findall(r"\w+|[^\w\s]", s.lower())
def stem(w):
    for x in ('ing', 'ies', 'ed', 'es', 's', 'ly', 'er'):
        if w.endswith(x) and len(w) - len(x) >= 3: w = w[:-len(x)]; break
    return w[:-1] if len(w) > 3 and w[-1] in 'ey' or len(w) > 3 and w[-1] == w[-2] else w

# ---------- SNLI ----------
FN = set('a an the is are be was were of in on at to and with for . , \' s his her their its it there some by from'.split())
def sf(ph):
    p, h = map(tok, ph); ps = [stem(w) for w in p]; hs = [stem(w) for w in h]; P = set(ps); PB = set(zip(ps, ps[1:]))
    miss = [w for w in hs if w not in P]; mc = [w for w in miss if w not in FN]; Hs = set(hs); un = [w for w in ps if w not in Hs and w not in FN]
    f = {'h=' + w for w in h} | {'b=' + a + ' ' + b for a, b in zip(['<s>'] + h, h + ['</s>'])} | {'m=' + w for w in mc} | {'k=' + w for w in hs if w in P}
    f |= {'t=' + ' '.join(x) for x in zip(h, h[1:], h[2:])}
    f |= {'x=' + a + '|' + b for a in set(un) for b in set(mc)}                       # premise-only x hypothesis-only
    f |= {'y=' + a + '|' + b for a in P - FN for b in set(mc)}
    nb = sum(b not in PB for b in zip(hs, hs[1:])); lr = len(h) / max(1, len(p))
    f |= {f'nm={min(len(mc), 6)}', f'nM={min(len(miss), 8)}', f'nb={min(nb, 8)}', f'lh={min(len(h), 14)}', f'lr={int(min(lr, 1.5) * 8)}', f'nmb={min(len(mc), 4)},{min(nb, 5)}', f'nml={min(len(mc), 4)},{min(len(h), 12) // 2}', f'fm={h[0]}|{min(len(mc), 3)}'}
    f |= {'mb=' + a + ' ' + b for a, b in zip(hs, hs[1:]) if (a, b) not in PB and a in P and b in P}
    f |= {f'mn={w}|{min(len(mc), 3)}' for w in mc}
    return list(f)
def hashrow(ph): return np.unique(np.array([hash(x) & (2 ** 24 - 1) for x in sf(ph)], np.int32))
def build(R):
    with Pool(8) as p: H = p.map(hashrow, R, chunksize=2000)
    return sp.csr_matrix((np.ones(sum(map(len, H)), np.float32), np.concatenate(H), np.cumsum([0] + [len(h) for h in H])), (len(H), 2 ** 24))
def pgram(X): T = X.T.tocsr(); return gram(T, T)
def snli(tr, y, te, nf, lams):
    X, Z = build(tr), build(te); k = 3; n = np.asarray(X.sum(0))[0]; pr = np.bincount(y) / len(y)
    N = np.stack([np.asarray(X[y == c].sum(0))[0] for c in range(k)]); chi = (((N - pr[:, None] * n) ** 2) / (pr[:, None] * n + 1e-9)).sum(0) * (n >= 4)
    top = np.argsort(-chi)[:nf]; rest = np.setdiff1d(np.where(n >= 2)[0], top)
    lo = lambda M, S: S[:, rest] @ (np.log(N[:, rest] + 1) - np.log(n[rest] * pr[:, None] + 1)).T       # NB evidence of the unselected tail
    # leave-one-out tail evidence for training rows, so that the ridge does not over-trust it
    Xr = X[:, rest].tocsr(); r = np.repeat(np.arange(len(y)), np.diff(Xr.indptr)); c = Xr.indices; T = np.zeros((len(y), k), np.float32); Nr, nr = N[:, rest], n[rest]
    for a in range(k): T[:, a] = np.bincount(r, np.log(Nr[a, c] - (y[r] == a) + 1) - np.log((nr[c] - 1) * pr[a] + 1), len(y))
    A = sp.hstack([X[:, top], sp.csr_matrix(T / 5), np.ones((len(y), 1))]).tocsr().astype(np.float32); B = sp.hstack([Z[:, top], sp.csr_matrix(lo(0, Z) / 5), np.ones((len(te), 1))]).tocsr().astype(np.float32)
    G = pgram(A); R = A.T @ np.eye(k, dtype=np.float32)[y]; out = {}
    for l in lams:
        H = G.copy() if len(lams) > 1 else G
        H[np.diag_indices(len(H))] += l; out[l] = B @ cho_solve(cho_factor(H, lower=True, overwrite_a=True, check_finite=False), R, check_finite=False)
    return out

# ---------- MRPC / STS-B ----------
class Sim:
    def fit(s, S):
        T = [tok(x) for x in S]; N = len(T); s.mx = math.log(N + 1)
        s.idf = {w: math.log((N + 1) / c) for w, c in C(x for t in T for w in t for x in {w, stem(w)}).items()}
        cg = C(g for x in S for g in set(s.cg(x))); s.ci = {g: math.log((N + 1) / c) for g, c in cg.items()}
        # distributional word vectors: truncated SVD (linear algebra) of the train PPMI co-occurrence matrix
        v = {w: i for i, w in enumerate(w for w, c in C(stem(w) for t in T for w in t).items() if c > 1)}; co = C()
        for t in T:
            t = [v.get(stem(w)) for w in t]
            for i, a in enumerate(t):
                for j in range(i + 1, min(len(t), i + 6)):
                    if a is not None and t[j] is not None: co[a, t[j]] += 1; co[t[j], a] += 1
        k = np.array(list(co)); d = np.array(list(co.values()), float); M = sp.csr_matrix((d, (k[:, 0], k[:, 1])), (len(v),) * 2); r = np.asarray(M.sum(1))[:, 0] + 1
        M = M.tocoo(); q = np.log(M.data * r.sum() / (r[M.row] * r[M.col] ** 1)); q[q < 0] = 0
        U, D, _ = sp.linalg.svds(sp.csr_matrix((q, (M.row, M.col)), M.shape), k=100, v0=np.ones(len(v))); U = U * np.sqrt(D); s.vec = {w: U[i] / (np.linalg.norm(U[i]) + 1e-9) for w, i in v.items()}
        return s
    @staticmethod
    def cg(x): x = ' ' + ' '.join(tok(x)) + ' '; return [x[i:i + n] for n in (3, 4) for i in range(len(x) - n + 1)]
    def w(s, x): return s.idf.get(x, s.mx)
    def f(s, a0, b0):
        a, b = tok(a0), tok(b0); r = []
        for X, Y in ((a, b), ([stem(w) for w in a], [stem(w) for w in b])):
            for n in (1, 2, 3, 4):
                A, B = C(zip(*[X[i:] for i in range(n)])), C(zip(*[Y[i:] for i in range(n)])); m = sum((A & B).values()); u, v = sum(A.values()), sum(B.values())
                r += [m / max(1, min(u, v)), m / max(1, max(u, v)), 2 * m / max(1, u + v)]
            A, B = set(X), set(Y); W = lambda S: sum(s.w(x) for x in S); m = W(A & B); r += [m / max(1e-9, W(A)), m / max(1e-9, W(B)), m / max(1e-9, W(A | B)), W(A - B), W(B - A), max([s.w(x) for x in A ^ B] or [0]), len(A - B), len(B - A)]
            r.append(sum(s.w(x) ** 2 for x in A & B) / math.sqrt(sum(s.w(x) ** 2 for x in A) * sum(s.w(x) ** 2 for x in B) + 1e-9))
        A, B = C(s.cg(a0)), C(s.cg(b0)); g = lambda x: s.ci.get(x, s.mx); d = lambda X, Y: sum(X[k] * Y[k] * g(k) ** 2 for k in X if k in Y)
        r += [d(A, B) / math.sqrt(d(A, A) * d(B, B) + 1e-9), difflib.SequenceMatcher(None, a, b, False).ratio(), difflib.SequenceMatcher(None, ' '.join(a), ' '.join(b), False).ratio()]
        def al(X, Y):      # soft alignment of words by max(char similarity, distributional similarity)
            t = z = 0; lo = 1.
            for x in set(X):
                bst = 0
                for y in set(Y):
                    if x == y: bst = 1; break
                    p = len(os.path.commonprefix([x, y])); q = p / max(len(x), len(y)); q = q if p >= 3 else 0
                    u, v = s.vec.get(stem(x)), s.vec.get(stem(y))
                    if u is not None and v is not None: q = max(q, .9 * float(u @ v))
                    bst = max(bst, q)
                w = s.w(x); t += w * bst; z += w; lo = min(lo, bst)
            return t / max(z, 1e-9), lo
        p, q = al(a, b), al(b, a); r += [p[0], q[0], min(p[0], q[0]), (p[0] + q[0]) / 2, p[1], q[1]]
        def mv(X): return sum((s.w(x) * s.vec[stem(x)] for x in X if stem(x) in s.vec), np.zeros(100))
        u, v = mv(a), mv(b); r.append(float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
        A, B = ({x for x in t if x.isdigit()} for t in (a, b)); r += [len(A ^ B), len(A & B), float(A == B)]
        NG = {'not', 'no', 'never', 't', 'without', 'nor'}; r += [float(bool(NG & set(a)) != bool(NG & set(b)))]
        A, B = (set(re.findall(r'\b[A-Z]\w+', t)) for t in (a0, b0)); r += [len(A ^ B), len(A & B) / max(1, len(A | B))]
        r += [len(a), len(b), abs(len(a) - len(b)), min(len(a), len(b)) / max(len(a), len(b)), float(a[:1] == b[:1]), float(a[-2:-1] == b[-2:-1])]
        return r
def rbf(A, B, g): return np.exp(-g * np.maximum(0, (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T) / A.shape[1])
def sim_models(X, y, Z):
    m, s = X.mean(0), X.std(0) + 1e-6; A, B = (X - m) / s, np.clip((Z - m) / s, -6, 6); mu = y.mean()
    rf = np.mean([ExtraTreesRegressor(400, min_samples_leaf=3, max_features=.35, n_jobs=8, random_state=i).fit(X, y).predict(Z) for i in range(1)], 0)
    kr = rbf(B, A, .3) @ np.linalg.solve(rbf(A, A, .3) + 1. * np.eye(len(A)), y - mu) + mu
    return {'rf': rf, 'kr': kr, 'avg': (rf + kr) / 2}
def corr(p, g): u, v = 100 * pearsonr(p, g)[0], 100 * spearmanr(p, g)[0]; return {'avg_corr': (u + v) / 2, 'pearson': u, 'spearman': v}

def main(ds, dev):
    t0 = time.time(); ev = 'validation' if ds == 'stsb' else 'test'; a, b = ('premise', 'hypothesis') if ds == 'snli' else ('sentence1', 'sentence2')
    tr = [r for r in load(CAT, ds, 'train') if r['label'] != -1]
    if dev:
        if ds == 'snli':
            ps = sorted({r[a] for r in tr}); random.Random(0).shuffle(ps); D = set(ps[:1500]); te = [r for r in tr if r[a] in D]; tr = [r for r in tr if r[a] not in D][:150000]
        else: random.Random(0).shuffle(tr); n = len(tr) // 4; te, tr = tr[:n], tr[n:]
    else: te = [r for r in load(CAT, ds, ev) if r['label'] != -1]
    y, g = np.array([r['label'] for r in tr]), np.array([r['label'] for r in te]); T, E = ([(r[a], r[b]) for r in R] for R in (tr, te))
    if ds == 'snli':
        S = snli(T, y, E, 12000 if dev else 40000, [3., 30.] if dev else [10.])
        if dev: print('DEV snli', {l: round(100 * np.mean(s.argmax(1) == g), 2) for l, s in S.items()}, round(time.time() - t0), flush=True); return
        M = {'accuracy': 100 * np.mean(S[10.].argmax(1) == g)}; d = 'Closed-form ridge on chi2-selected lexical + premise-hypothesis cross features, NB tail evidence'
    else:
        m = Sim().fit([x for t in T for x in t]); X, Z = (np.array([m.f(*t) for t in R]) for R in (T, E)); P = sim_models(X, y.astype(float), Z)
        sc = lambda p: corr(p, g) if ds == 'stsb' else {'accuracy': 100 * np.mean((p > .5) == g), 'f1': 100 * f1_score(g, p > .5)}
        if dev: print('DEV', ds, {k: [round(x, 2) for x in sc(p).values()] for k, p in P.items()}, round(time.time() - t0), flush=True); return
        M = sc(P['avg']); d = 'Extra-trees + RBF kernel ridge on overlap/alignment/SVD similarity features'
    save(2, CAT, ds, d, ev, len(tr), len(te), M, t0)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['snli', 'mrpc', 'stsb']: main(d, '--dev' in sys.argv)
