"""Iter 3: quadratic-kernel ridge (all feature pairs) blended with the linear ridge, stacked tag context, distributional clusters, Viterbi."""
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iter2 as I2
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
from scipy.linalg import cho_factor, cho_solve
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
CAT = 'sequence_labeling'
C = collections.Counter
# blend weight of the quadratic kernel, emission scale, transition weight, O offset: chosen on an internal split of train (--dev)
HP = {'conll2003': (.8, 8., .3, 0.), 'ud_ewt_pos': (.8, 14., .6, 0.), 'wnut17': (.8, 8., .3, -2.)}
CHUNK = 70000

def clusters(S, ks=(40, 200)):
    """k-means over SVD of the train left/right-neighbour PPMI matrix: distributional word classes from train text only."""
    c = C(w.lower() for s in S for w in s); v = {w: i for i, (w, n) in enumerate(c.most_common()) if n > 1}; n = len(v); m = min(n, 2000); co = C()
    for s in S:
        t = [v.get(w.lower(), n) for w in s]
        for a, b in zip(t, t[1:]):
            if a < n and b < m: co[a, b] += 1
            if b < n and a < m: co[b, m + a] += 1
    k = np.array(list(co)); d = np.array(list(co.values()), float); M = sp.csr_matrix((d, (k[:, 0], k[:, 1])), (n, 2 * m)); r = np.asarray(M.sum(1))[:, 0] + 1; q = np.asarray(M.sum(0))[0] + 1
    M = M.tocoo(); x = np.log(M.data * r.sum() / (r[M.row] * q[M.col])); x[x < 0] = 0; U, D, _ = sp.linalg.svds(sp.csr_matrix((x, (M.row, M.col)), M.shape), k=50, v0=np.ones(min(M.shape))); U = normalize(U * np.sqrt(D))
    L = [KMeans(k, n_init=1, max_iter=30, random_state=0).fit(U, sample_weight=np.sqrt(r)).labels_ for k in ks]; return {w: tuple(int(l[i]) for l in L) for w, i in v.items()}

def base(R, cl):
    """(lexical contextual features of iter 2 + cluster features, compact feature set for the quadratic kernel)"""
    F, Q = [], []
    for s, _ in R:
        f0 = I2.feats(s); c = [cl.get(w.lower(), ('u', 'u')) for w in s]; z = ('_', '_'); H = ['<'] + [I2.shape(w) for w in s] + ['>']; n = len(s); L = [w.lower() for w in s]
        for i, f in enumerate(f0):
            p, q = c[i - 1] if i else z, c[i + 1] if i + 1 < n else z; b, d = c[i - 2] if i > 1 else z, c[i + 2] if i + 2 < n else z
            g = [f'c0={c[i][0]}', f'C0={c[i][1]}', f'c-={p[0]}', f'c+={q[0]}', f'C-={p[1]}', f'C+={q[1]}', f'c--={b[1]}', f'c++={d[1]}', f'cc-={p[0]} {c[i][0]}', f'cc+={c[i][0]} {q[0]}', f'ccc={p[0]} {c[i][0]} {q[0]}', f'c-c+={p[1]} {q[1]}']
            F.append(f + g); w, l = s[i], L[i]
            k = ['W=' + w, 'w=' + l, 'h=' + H[i + 1], f[4], 'h-=' + H[i], 'h+=' + H[i + 2], 'w-=' + (L[i - 1] if i else '<'), 'w+=' + (L[i + 1] if i + 1 < n else '>'), 'w--=' + (L[i - 2] if i > 1 else '<'), 'w++=' + (L[i + 2] if i + 2 < n else '>')] + g[:8]
            k += [f's{j}=' + l[-j:] for j in range(1, 5) if len(l) > j] + [f'p{j}=' + l[:j] for j in range(1, 5) if len(l) > j] + [f'dg{any(x.isdigit() for x in w)}', f'hy{"-" in w}', f'len{min(len(w), 8)}'] + (['s-=' + L[i - 1][-3:]] if i else []) + (['s+=' + L[i + 1][-3:]] if i + 1 < n else [])
            Q.append(k)
    return F, Q
def ctxf(P, L):
    """Stacked context: predicted tags of the neighbouring tokens (first-stage scores)."""
    O, p = [], 0; A = P.argmax(1)
    for n in L:
        a = ['<', '<'] + [str(x) for x in A[p:p + n]] + ['>', '>']
        for i in range(n): O.append(['t-=' + a[i + 1], 't+=' + a[i + 3], 't--=' + a[i], 't++=' + a[i + 4], 't-+=' + a[i + 1] + ' ' + a[i + 3], 't-0=' + a[i + 1] + ' ' + a[i + 2], 't0+=' + a[i + 2] + ' ' + a[i + 3]])
        p += n
    return O
def mat(F, v):
    ip, ix = [0], []
    for f in F: ix += sorted({v[x] for x in f if x in v}); ip.append(len(ix))
    return sp.csr_matrix((np.ones(len(ix), np.float32), ix, ip), (len(F), len(v)))
def quad(Q, y, k, Z, chunk=CHUNK, lam=.5):
    c = C(x for f in Q for x in set(f)); v = {x: i for i, (x, n) in enumerate(c.items()) if n > 1}; v = {x: i for i, x in enumerate(v)}; A, B = normalize(mat(Q, v)), normalize(mat(Z, v)); S = 0; m = -(-len(y) // chunk); b = np.arange(len(y)) * m // len(y)
    for j in range(m):         # contiguous blocks, one exact solve each, averaged
        ix = np.where(b == j)[0]; K = gram(A[ix], A[ix]); K = (K + 1); K *= K; K[np.diag_indices(len(K))] += lam; T = np.eye(k)[y[ix]]; mu = np.bincount(y, minlength=k) / len(y)
        a = I2_chol(K, T - mu); del K
        for s in range(0, B.shape[0], 20000):
            G = gram(B[s:s + 20000], A[ix]) + 1; G *= G
            if s == 0 and j == 0: S = np.zeros((B.shape[0], k))
            S[s:s + 20000] += (G @ a + mu) / m
    return S
def I2_chol(K, Y, bs=4000):
    from scipy.linalg import cholesky, solve_triangular
    n = len(K); Y = Y.astype(np.float32).copy()
    for s in range(0, n, bs):
        e = min(n, s + bs); L = K[s:e, s:e] = cholesky(K[s:e, s:e], lower=True, check_finite=False); Y[s:e] = solve_triangular(L, Y[s:e], lower=True, check_finite=False)
        if e < n:
            K[e:, s:e] = solve_triangular(L, K[e:, s:e].T, lower=True, check_finite=False).T; Y[e:] -= K[e:, s:e] @ Y[s:e]
            for a in range(e, n, bs): K[a:, a:a + bs] -= K[a:, s:e] @ K[a:a + bs, s:e].T
    for s in reversed(range(0, n, bs)):
        e = min(n, s + bs)
        if e < n: Y[s:e] -= K[e:, s:e].T @ Y[e:]
        Y[s:e] = solve_triangular(K[s:e, s:e], Y[s:e], lower=True, trans=1, check_finite=False)
    return Y
def lin(F, y, k, Z, maxf, lam=1.):
    c = C(x for f in F for x in set(f)); v = {x: i for i, (x, n) in enumerate(c.most_common(maxf)) if n > 1}; X = mat(F, v); G = gram(X.T.tocsr(), X.T.tocsr()); G[np.diag_indices(len(G))] += lam
    w = cho_solve(cho_factor(G, lower=True, overwrite_a=True, check_finite=False), X.T @ np.eye(k, dtype=np.float32)[y], check_finite=False); return mat(Z, v) @ w

def main(ds, dev):
    t0 = time.time(); tr = I2.data(ds, 'train')
    if dev: n = len(tr) * 85 // 100; te, tr = tr[n:], tr[:n] if ds == 'wnut17' else tr[:n // 2]
    else: te = I2.data(ds, 'test')
    tags = sorted({t for _, ts in tr for t in ts}); ix = {t: i for i, t in enumerate(tags)}; k = len(tags); mf = 15000 if dev else 40000
    cl = clusters([s for s, _ in tr]); (F, Q), (G, Z) = base(tr, cl), base(te, cl); y = np.array([ix[t] for _, ts in tr for t in ts]); L, M = [len(s) for s, _ in tr], [len(s) for s, _ in te]
    # stage 1 out-of-fold predictions for train (4 sentence-contiguous folds), full model for eval
    fold = np.repeat(np.arange(len(tr)) * 4 // len(tr), L); P = np.zeros((len(y), k))
    for f in range(4): a, b = np.where(fold != f)[0], np.where(fold == f)[0]; P[b] = lin([F[i] for i in a], y[a], k, [F[i] for i in b], 12000)
    R = lin(F, y, k, G, 12000); c1, c2 = ctxf(P, L), ctxf(R, M); F2, G2 = [a + b for a, b in zip(F, c1)], [a + b for a, b in zip(G, c2)]
    E1 = lin(F2, y, k, G2, mf); E2 = quad([a + b[:4] for a, b in zip(Q, c1)], y, k, [a + b[:4] for a, b in zip(Z, c2)]); E0 = lin(F, y, k, G, mf) if dev else 0
    A, bad = I2.trans([[ix[t] for t in ts] for _, ts in tr], k), I2.illegal(tags); Y = [t for _, t in te]
    if dev:
        for nm, E in (('lin', E0), ('lin+ctx', E1), ('quad', E2), ('mix.4', .6 * E1 + .4 * E2), ('mix.6', .4 * E1 + .6 * E2), ('mix.8', .2 * E1 + .8 * E2)):
            r = [(round(float(list(I2.metric(ds, Y, I2.decode(E, M, A, bad, tags, (0, sc, tw, off))).values())[0]), 2), sc, tw, off) for sc in (8., 14.) for tw in (.3, .6, 1.) for off in ((0.,) if ds == 'ud_ewt_pos' else (0., -1., -2.))]
            print('DEV', ds, nm, sorted(r, reverse=True)[:3], round(time.time() - t0), flush=True)
        return
    b, sc, tw, off = HP[ds]; E = (1 - b) * E1 + b * E2
    save(3, CAT, ds, 'Stacked linear ridge + quadratic-kernel ridge with train-derived word clusters + Viterbi', 'test', len(tr), len(te), I2.metric(ds, Y, I2.decode(E, M, A, bad, tags, (0, sc, tw, off))), t0)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['conll2003', 'ud_ewt_pos', 'wnut17']: main(d, '--dev' in sys.argv)
