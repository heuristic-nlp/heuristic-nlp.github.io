"""Iter 3: iter-2 phrase-based SMT + lexicalised reordering, word-class LM, 5-gram KN LM, OOV stem back-off, wider search."""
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
import iter2 as I2, subprocess, shutil, numpy as np, scipy.sparse as sp
CAT = 'machine_translation'; C = collections.Counter; TK = I2.TK
CFG = {'multi30k_en_de': dict(ml=7, dl=6, lm=5, lr=1, cl=1, beam=100, i1=5, i2=8), 'iwslt2017_en_de': dict(ml=6, dl=6, lm=5, lr=1, cl=1, beam=80), 'opus_books_en_fr': dict(ml=6, dl=5, lm=5, lr=1, cl=1, beam=80)}
MBR = 0     # posterior sharpness for MBR; 0 = plain 1-best (MBR gave no gain on the internal split, --dev)

def classes(T, k=100):
    """k-means on SVD of the neighbour PPMI matrix of the train target side (Lloyd iterations; no gradients)."""
    from sklearn.cluster import KMeans; from sklearn.preprocessing import normalize
    c = C(w for t in T for w in t); v = {w: i for i, (w, n) in enumerate(c.most_common()) if n > 3}; n = len(v); m = min(n, 1000); co = C()
    for t in T:
        t = [n] + [v.get(w, n) for w in t] + [n]
        for a, b in zip(t, t[1:]):
            if a < n and b < m: co[a, b] += 1
            if b < n and a < m: co[b, m + a] += 1
    K = np.array(list(co)); d = np.array(list(co.values()), float); M = sp.csr_matrix((d, (K[:, 0], K[:, 1])), (n, 2 * m)); r = np.asarray(M.sum(1))[:, 0] + 1; q = np.asarray(M.sum(0))[0] + 1; M = M.tocoo()
    x = np.log(M.data * r.sum() / (r[M.row] * q[M.col])); x[x < 0] = 0; U, D, _ = sp.linalg.svds(sp.csr_matrix((x, (M.row, M.col)), M.shape), k=40, v0=np.ones(min(M.shape))); U = normalize(U * np.sqrt(D))
    L = KMeans(k, n_init=1, max_iter=25, random_state=0).fit(U, sample_weight=np.sqrt(r)).labels_
    sh = lambda w: 'd' if any(x.isdigit() for x in w) else 'C' if w.strip(I2.J)[:1].isupper() else 'p' if not any(x.isalnum() for x in w) else 'l'
    ids = {}; return lambda w: ids.setdefault(int(L[v[w]]) if w in v else sh(w) + w[-2:].lower() * (sh(w) == 'l'), len(ids) + 2)

def stem(w):
    for x in ('ing', 'ed', 'es', 's', 'ly', "er"):
        if w.endswith(x) and len(w) - len(x) >= 4: return w[:-len(x)]
    return w[:-1] if w.endswith('e') and len(w) > 4 else w

# If the distortion limit leaves no complete hypothesis, decode that sentence again with a wider limit.
_A, _B = "static vector<Res> decode(const V&s,int nb){int n=s.size();", "if(seen.insert(r.o).second)R.push_back(r);}\n return R;}"
assert I2.CPP.count(_A) == 1 and I2.CPP.count(_B) == 1
I2.CPP = I2.CPP.replace(_A, "static vector<Res> decode(const V&s,int nb,int xd=0){const int DL=::DL+xd;int n=s.size();").replace(_B, _B.replace("return R;", "if(R.empty())return decode(s,nb,xd+4);return R;"))

class SMT(I2.SMT):
    cls = None
    def run(s, P, src, ref=None, w=None, **o):
        P = [(a, b) for a, b in P if 0 < len(a) <= 90 and 0 < len(b) <= 90 and len(a) < 4 * len(b) + 6 and len(b) < 4 * len(a) + 6]
        voc = C(x.lower() for a, _ in P for x in a); by = {}
        for x, n in voc.most_common():
            if x.isalpha(): by.setdefault(stem(x), x)
        def low(x):       # unseen lower-case source words fall back to the most frequent train word with the same stem
            l = x.lower(); return by.get(stem(l), l) if l not in voc and x == l else l
        sv, tv = {'<null>': 0}, {'<s>': 0, '</s>': 1}; enc = lambda t, v: ' '.join(str(v.setdefault(x, len(v))) for x in t) + '\n'; L, own = [], []
        for i, a in enumerate(src):
            while len(a) > 90: c = max([k + 1 for k in range(30, 90) if a[k] in ',;.:!?'] or [90]); L.append(a[:c]); own.append(i); a = a[c:]
            L.append(a); own.append(i)
        Tt = [s.tc(b) for _, b in P]
        with open(s.D + '/s', 'w') as f: f.writelines(enc([x.lower() for x in a], sv) for a, _ in P)
        with open(s.D + '/t', 'w') as f: f.writelines(enc(b, tv) for b in Tt)
        with open(s.D + '/e', 'w') as f: f.writelines(enc([low(x) for x in a], sv) for a in L)
        if ref:
            with open(s.D + '/r', 'w') as f: f.writelines(enc(s.tc(b), tv) for b in ref)
        if s.cls is None: s.cls = classes(Tt)
        with open(s.D + '/cls', 'w') as f: f.write(' '.join(str(i if i < 2 else s.cls(x)) for x, i in tv.items()))
        if w: open(s.D + '/w', 'w').write(w)
        elif os.path.exists(s.D + '/w'): os.remove(s.D + '/w')
        subprocess.check_call([s.D + '/m', s.D] + [str(x) for kv in {**o, 'ns': len(sv), 'nt': len(tv) + 1}.items() for x in kv]); ti = {i: x for x, i in tv.items()}; N = [[] for _ in L]
        with open(s.D + '/o') as f:
            for l in f: l = l.split(); k = int(l[0]); N[k].append((float(l[1]), [ti[int(x)] if int(x) >= 0 else L[k][-int(x) - 1] for x in l[2:]]))
        with open(s.D + '/w') as f: w = f.read()
        def join(t):
            out = [[] for _ in src]
            for k, n in enumerate(N): out[own[k]] += mbr(n, t)
            r = [I2.detok(x) for x in out]; return [h[:1].upper() + h[1:] if s.first else h for h in r]
        return join, w

def mbr(N, t):
    """Minimum-Bayes-risk choice: hypothesis with the highest expected n-gram F-score against the n-best posterior."""
    if t == 0 or len(N) < 2: return N[0][1]
    p = np.exp(t * (np.array([s for s, _ in N]) - N[0][0])); p /= p.sum(); G = [[C(zip(*[h[i:] for i in range(n)])) for n in range(1, 5)] for _, h in N]; ln = [len(h) for _, h in N]; el = float(p @ ln); best = (-1, 0)
    E = [C() for _ in range(4)]
    for q, g in zip(p, G):
        for n in range(4):
            for x in g[n]: E[n][x] += q
    for i, g in enumerate(G):
        v = sum(sum(E[n][x] for x in g[n]) * 2 / (max(1, ln[i] - n) + max(1, el - n)) for n in range(4)) + .02 * p[i]
        if v > best[0]: best = (v, i)
    return N[best[1]][1]

def main(ds, dev):
    import sacrebleu
    t0 = time.time(); tr, te = I2.pairs(ds); ix = list(range(len(tr))); random.Random(1).shuffle(ix); nt = 1500 if ds[0] == 'm' else 1000; o = CFG[ds]
    if dev: ix = ix[:int(os.environ.get('NTR', 20000))]; nt = 600
    m = SMT(tr); short = [i for i in ix[:3 * nt] if 0 < len(m.T[i][0]) <= 50 and 0 < len(m.T[i][1])]; tune = short[:nt]; st = set(tune); ix = tune + [i for i in ix if i not in st]; hold = ix[nt:nt + 1000] if dev else []; sub = [m.T[i] for i in ix[nt + len(hold):]]
    _, w = m.run(sub, [m.T[i][0] for i in tune], [m.T[i][1] for i in tune], tune=4 if dev else 7, **o)
    if dev:
        f, _ = m.run(sub, [m.T[i][0] for i in hold], w=w, nbest=50, **o); r = [tr[i][1] for i in hold]
        print('DEV', ds, len(sub), 'MBR', {t: round(sacrebleu.corpus_bleu(f(t), [r]).score, 2) for t in (0, 5, 10, 20, 40)}, round(time.time() - t0), flush=True)
    else:
        f, _ = m.run(m.T, [TK.findall(a) for a, _ in te], w=w, nbest=1, **{**o, 'beam': 200}); r = [b for _, b in te]; h = f(MBR)
        save(3, CAT, ds, 'Phrase-based SMT + lexicalised reordering, class LM, 5-gram KN LM, stem back-off, MERT', 'test', len(tr), len(te), {'bleu': sacrebleu.corpus_bleu(h, [r]).score, 'chrf': sacrebleu.corpus_chrf(h, [r]).score}, t0)
    shutil.rmtree(m.D)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['multi30k_en_de', 'iwslt2017_en_de', 'opus_books_en_fr']: main(d, '--dev' in sys.argv)
