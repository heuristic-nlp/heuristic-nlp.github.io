"""Iter 3: multi-view kernel ridge (NB-scaled word 1-3-grams + character n-grams, linear + quadratic kernels), exact Cholesky solves."""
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
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
CAT = 'text_classification'
# (char-view weight, quadratic-kernel weight, lambda) chosen on internal train splits (--dev)
HP = {'ag_news': (.5, .5, .3), 'imdb': (.5, 0, 1.), 'sst2': (.3, .5, 1.)}

def view(tr, y, te, **kw):
    v = CountVectorizer(binary=True, dtype=np.float32, **kw); X, Z = v.fit_transform(tr), v.transform(te); k = y.max() + 1; R = []
    for c in range(k):
        p, q = np.asarray(X[y == c].sum(0))[0] + 1, np.asarray(X[y != c].sum(0))[0] + 1; R.append(np.log(p / p.sum() / (q / q.sum())))
    r = sp.diags(np.sqrt(np.mean(np.square(R), 0)).astype(np.float32)); return normalize(X @ r).tocsr(), normalize(Z @ r).tocsr()

def fit_predict(tr, y, te, hps, chunk):
    V = [view(tr, y, te, ngram_range=(1, 3), token_pattern=r"\w+|[^\w\s]", min_df=2), view(tr, y, te, analyzer='char_wb', ngram_range=(3, 5), min_df=4, max_features=400000)]
    S = {h: 0 for h in hps}; o = np.random.RandomState(0).permutation(len(y)); k = y.max() + 1
    for part in np.array_split(o, -(-len(y) // chunk)):
        T = np.eye(k)[y[part]]; mu = T.mean(0); G = [(gram(A[part], A[part]), gram(B, A[part])) for A, B in V]
        for h in hps:
            cw, qw, lam = h
            def comb(i):
                K = G[0][i] * (1 - cw)
                K += G[1][i] * cw
                if qw: K += qw * 4 * K * K
                return K
            K = comb(0); K[np.diag_indices(len(K))] += lam; Kt = comb(1)
            S[h] = S[h] + Kt @ I2.chol_solve(K, T - mu) + mu
            del K
    return {h: s.argmax(1) for h, s in S.items()}

def main(ds, dev):
    t0 = time.time(); f, ev = ('sentence', 'validation') if ds == 'sst2' else ('text', 'test'); tr = load(CAT, ds, 'train')
    if dev: tr, te = I2.split(ds, tr, f, ntr=12000)
    else: te = load(CAT, ds, ev)
    y, g = np.array([r['label'] for r in tr]), np.array([r['label'] for r in te])
    H = [(0, 0, 1.), (.5, 0, 1.), (.3, .5, 1.), (.5, .5, 1.), (.5, .5, 3.), (.5, .5, .3), (.5, 1., 1.), (.7, .5, 1.)] if dev else [HP[ds]]
    P = fit_predict([r[f] for r in tr], y, [r[f] for r in te], H, 60000 if ds == 'ag_news' else 70000)
    if dev: print('DEV', ds, len(tr), {h: round(100 * float(np.mean(p == g)), 2) for h, p in P.items()}, round(time.time() - t0), flush=True)
    else: save(3, CAT, ds, 'Exact kernel ridge, NB-scaled word 1-3-gram + char 3-5-gram views, linear+quadratic kernel', ev, len(tr), len(te), {'accuracy': 100 * np.mean(P[HP[ds]] == g)}, t0)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['ag_news', 'imdb', 'sst2']: main(d, '--dev' in sys.argv)
