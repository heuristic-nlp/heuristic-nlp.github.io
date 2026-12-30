from iter1 import *
from multiprocessing import Pool

def symmetrize(st, ts, I, J):
    f = set(st); r = set(ts); union = f | r; A = f & r
    sa = {i for i, _ in A}; ta = {j for _, j in A}
    nb = ((-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    added = True
    while added:
        added = False
        for i, j in sorted(A):
            for di, dj in nb:
                p = (i + di, j + dj)
                if p in union and p not in A and (p[0] not in sa or p[1] not in ta):
                    A.add(p); sa.add(p[0]); ta.add(p[1]); added = True
    for d in (f, r):
        for i, j in sorted(d):
            if i not in sa and j not in ta: A.add((i, j)); sa.add(i); ta.add(j)
    return A

def align_both(S, T, **kw):
    a = Align(S, T, **kw); gc.collect()
    b = Align(T, S, **kw); gc.collect()
    rev = {k: [(i, j) for j, i in l] for k, l in zip(b.keep, b.links)}
    return {k: symmetrize(l, rev[k], len(S[k]), len(T[k])) for k, l in zip(a.keep, a.links)}

class Model:
    def __init__(self, S, T, A, E, maxs=5, maxt=7, order=4):
        """Phrase table (restricted to source phrases occurring in E; counts over all of train) and KN LM."""
        need = {' '.join(s[i:i + L]) for s in E for L in range(1, maxs + 1) for i in range(len(s) - L + 1)}
        pair = collections.Counter(); cs = collections.Counter(); ct = collections.Counter()
        wst = collections.Counter(); ws = collections.Counter(); wt = collections.Counter()
        for k, a in A.items():
            s, t = S[k], T[k]; I, J = len(s), len(t)
            bys = [[] for _ in range(I)]; byt = [[] for _ in range(J)]
            for i, j in a: bys[i].append(j); byt[j].append(i)
            for i in range(I):
                for j in (bys[i] or [None]):
                    v = t[j] if j is not None else ''; wst[s[i], v] += 1; ws[s[i]] += 1; wt[v] += 1
            for j in range(J):
                if not byt[j]: wst['', t[j]] += 1; ws[''] += 1; wt[t[j]] += 1
            for i1 in range(I):
                lo, hi = J, -1
                for i2 in range(i1, min(I, i1 + maxs)):
                    for j in bys[i2]: lo = min(lo, j); hi = max(hi, j)
                    if hi < 0 or hi - lo >= maxt: continue
                    if any(x < i1 or x > i2 for j in range(lo, hi + 1) for x in byt[j]): continue
                    src = ' '.join(s[i1:i2 + 1]); inside = src in need
                    j1 = lo
                    while j1 >= 0 and (j1 == lo or not byt[j1]):
                        j2 = hi
                        while j2 < J and (j2 == hi or not byt[j2]) and j2 - j1 < maxt:
                            tg = ' '.join(t[j1:j2 + 1]); ct[tg] += 1
                            if inside: pair[src, tg] += 1; cs[src] += 1
                            j2 += 1
                        j1 -= 1
        by = collections.defaultdict(list)
        for (s, t), c in pair.items(): by[s].append((t, c))
        del pair
        tab = {}
        for s, lst in by.items():
            lst.sort(key=lambda x: -x[1] * x[1] / ct[x[0]])
            sw = s.split(' ') + ['']
            out = []
            for t, c in lst[:40]:
                tw = t.split(' ')
                lf = sum(math.log(max(max(wst[x, y] / (ws[x] or 1) for x in sw), 1e-7)) for y in tw)
                lr = sum(math.log(max(max(wst[x, y] / (wt[y] or 1) for y in tw + ['']), 1e-7)) for x in sw[:-1])
                d = max(c - 0.4, 0.1)
                out.append((tuple(tw), (math.log(d / cs[s]), math.log(d / max(ct[t], c)), lf, lr, 1.0, float(len(tw)), 1.0 / c)))
            tab[s] = out
        self.tab = tab; self.order = order
        del ct, wst; gc.collect()
        self.lm(T, order)

    def lm(self, T, n):
        """Interpolated Kneser-Ney n-gram model."""
        C = [None] * (n + 1)
        C[n] = collections.Counter()
        starts = [collections.Counter() for _ in range(n + 1)]
        for t in T:
            s = ['<s>'] + t + ['</s>']
            for i in range(1, len(s)):
                if i - n + 1 >= 0: C[n][tuple(s[i - n + 1:i + 1])] += 1
                else: starts[i + 1][tuple(s[:i + 1])] += 1
        for k in range(n - 1, 0, -1):
            c = collections.Counter(g[1:] for g in C[k + 1])
            c.update(starts[k]); C[k] = c
        P, B = {}, {}
        tot = sum(C[1].values()); V = len(C[1])
        for g, c in C[1].items(): P[g] = max(c - 0.75, 0.25) / tot
        for k in range(2, n + 1):
            items = C[k] if k < n else C[n]
            ctot = collections.Counter(); cn = collections.Counter()
            for g, c in items.items(): ctot[g[:-1]] += c; cn[g[:-1]] += 1
            for h_, c in ctot.items(): B[h_] = 0.75 * cn[h_] / c
            for g, c in items.items():
                low = P.get(g[1:])
                if low is None: low = P.get(g[-1:], 1.0 / V)
                P[g] = max(c - 0.75, 0.0) / ctot[g[:-1]] + B[g[:-1]] * low
        self.P = {g: math.log(p) for g, p in P.items()}
        self.B = {g: math.log(b) for g, b in B.items()}

    def lp(self, g):
        bo = 0.0; P = self.P; B = self.B
        while True:
            v = P.get(g)
            if v is not None: return bo + v
            if len(g) == 1: return bo - 12.0
            bo += B.get(g[:-1], 0.0); g = g[1:]

M = None
# weights: p(t|s), p(s|t), lex(t|s), lex(s|t), phrase penalty, word count, rarity, language model, distortion
WEIGHTS = [0.2, 0.2, 0.15, 0.15, -0.1, 0.2, -0.2, 0.55, 0.25]
CFG = dict(beam=30, topn=12, dlim=4)

def decode(src, w=None, cfg=None):
    w = w or WEIGHTS; cfg = cfg or CFG
    n = len(src)
    if not n: return []
    if n > 90: return decode(src[:60], w, cfg) + decode(src[60:], w, cfg)
    wlm, wd = w[7], w[8]; order = M.order; lpf = M.lp
    opts = {}
    best = [[-1e9] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(i + 1, min(n, i + 7) + 1):
            lst = M.tab.get(' '.join(src[i:j]))
            if not lst:
                if j > i + 1: continue
                lst = [((src[i],), (0.0, 0.0, -5.0, -5.0, 1.0, 1.0, 1.0))]
            sc = []
            for t, f in lst:
                base = sum(a * b for a, b in zip(w, f))
                est = base + wlm * sum(lpf(t[max(0, k - order + 1):k + 1]) for k in range(len(t)))
                sc.append((est, base, t))
            sc.sort(reverse=True)
            opts[i, j] = sc[:cfg['topn']]; best[i][j] = sc[0][0]
    for L in range(2, n + 1):
        for i in range(n - L + 1):
            j = i + L
            best[i][j] = max([best[i][j]] + [best[i][k] + best[k][j] for k in range(i + 1, j)])
    full = (1 << n) - 1
    fcache = {}
    def future(cov):
        v = fcache.get(cov)
        if v is None:
            v = 0.0; i = 0
            while i < n:
                if cov >> i & 1: i += 1; continue
                j = i
                while j < n and not cov >> j & 1: j += 1
                v += best[i][j]; i = j
            fcache[cov] = v
        return v
    stacks = [dict() for _ in range(n + 1)]
    stacks[0][0, ('<s>',), 0] = (0.0, 0.0, None)
    lmc = {}
    dlim = cfg['dlim']
    for c in range(n):
        items = sorted(stacks[c].items(), key=lambda x: -x[1][0])[:cfg['beam']]
        for (cov, st, end), (_, score, back) in items:
            fu = 0
            while cov >> fu & 1: fu += 1
            for i in range(fu, min(n, fu + dlim + 1)):
                if cov >> i & 1: continue
                jump = abs(i - end)
                if jump > dlim and i != fu: continue
                for j in range(i + 1, min(n, i + 7) + 1):
                    if cov >> (j - 1) & 1: break
                    if i != fu and j - fu > dlim: break
                    o = opts.get((i, j))
                    if not o: continue
                    nc = cov | (((1 << (j - i)) - 1) << i)
                    fc = future(nc); sc0 = score - wd * jump; tgt = stacks[c + j - i]
                    for est, base, t in o:
                        r = lmc.get((st, t))
                        if r is None:
                            h_ = st; l = 0.0
                            for x in t:
                                g = h_ + (x,); l += lpf(g); h_ = g[-(order - 1):]
                            r = lmc[st, t] = (l, h_)
                        s = sc0 + base + wlm * r[0]
                        key = (nc, r[1], j)
                        old = tgt.get(key)
                        tot = s + fc
                        if old is None or tot > old[0]: tgt[key] = (tot, s, (back, t))
    if not stacks[n]: return list(src)
    _, _, back = max(((s + wlm * lpf(st + ('</s>',)), s, b) for (_, st, _), (_, s, b) in stacks[n].items()), key=lambda x: x[0])
    out = []
    while back: out.append(back[1]); back = back[0]
    return [x for t in reversed(out) for x in t]

def _work(args):
    return detok(decode(args[0], args[1], args[2]))

def translate(pool, sents, w=None, cfg=None):
    return pool.map(_work, [(s, w or WEIGHTS, cfg or CFG) for s in sents], chunksize=8)

def main():
    global M
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        S, T, E, refs, split = prepare(ds)
        A = align_both(S, T, it1=4, it2=4)
        M = Model(S, T, A, E)
        print('model built', len(M.tab), len(M.P), round(time.time() - t0), flush=True)
        with Pool(NPROC) as p: hyps = translate(p, E)
        evaluate(2, ds, hyps, refs, split, len(S), 'Phrase-based SMT from scratch: bidirectional EM alignment (grow-diag-final-and), 4-gram Kneser-Ney LM, beam stack decoder, fixed weights', t0)

if __name__ == '__main__':
    main()
