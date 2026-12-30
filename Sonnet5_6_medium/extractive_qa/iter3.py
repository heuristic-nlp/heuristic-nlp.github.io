import iter1 as q1, iter2 as q2
from iter1 import *
def top_svd(P, k):
    """Truncated SVD via a direct symmetric eigendecomposition of P'P."""
    from scipy.linalg import eigh
    G = (P.T @ P).toarray()
    w, V = eigh(G, subset_by_index=[G.shape[0] - k, G.shape[0] - 1], overwrite_a=True, check_finite=False)
    s = np.sqrt(np.maximum(w, 1e-12))
    return (P @ V) / s, s
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor

TOPK = 20
WHS = ['who', 'whom', 'whose', 'when', 'where', 'why', 'what', 'which', 'other', 'how_x', 'how_many', 'how_much', 'how_long', 'how_old', 'how_far', 'how_tall', 'how_large', 'how_big']
SHS = ['year', 'num', 'month', 'ALL', 'Cap', 'punct', 'low']

def clusters(rows, ks=(64, 500)):
    """PPMI-SVD + k-means word classes from training contexts only (POS/entity-type substitute)."""
    sents = [[m.group().lower() for m in TOK.finditer(t)] for t in sorted({r['context'] for r in rows})]
    cnt = collections.Counter(w for x in sents for w in x)
    V = {w: i for i, (w, c) in enumerate(cnt.most_common(30000)) if c >= 3}
    C = 2000; rr = []; cc = []
    for x in sents:
        ids = [V.get(w, -1) for w in x]
        for i, a in enumerate(ids):
            if a < 0: continue
            for o, d in enumerate((-2, -1, 1, 2)):
                j = i + d
                b = C if not 0 <= j < len(ids) else ids[j]
                if 0 <= b <= C: rr.append(a); cc.append(o * (C + 1) + b)
    M = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(V), 4 * (C + 1)))
    r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel() ** 0.75; M = M.tocoo()
    val = np.maximum(0, np.log(M.data * c.sum() / (r[M.row] * c[M.col] + 1e-12)))
    U, s = top_svd(sp.csr_matrix((val, (M.row, M.col)), shape=M.shape), 100)
    Z = U * np.sqrt(s); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    words = list(V)
    return [dict(zip(words, KMeans(k, random_state=0, n_init=1, max_iter=50).fit_predict(Z))) for k in ks]

def topk(row):
    """Stage-1 top candidates with dense re-ranking features."""
    c, spans, s = q2.score(row)
    if not spans: return [], np.zeros((0, 1), np.float32)
    qt, wh, focus, content = question(row['question'])
    order = np.argsort(-s)
    prob = np.exp(np.clip((s - s.max()) * 12, -30, 0)); prob /= prob.sum()
    mass = np.zeros(len(c.tok)); starts = collections.defaultdict(float); ends = collections.defaultdict(float); text = collections.defaultdict(float)
    for (i, j, _), p in zip(spans, prob):
        mass[i:j] += p; starts[i] += p; ends[j] += p; text[' '.join(c.low[i:j])] += p
    total = sum(q1.ST.w(w) for w in content) + 1e-9
    ranked = rank_sents(c, content)
    have = set(c.stem); missing = sum(q1.ST.w(w) for w in content - have) / total
    texts, F = [], []
    for n, k in enumerate(order[:TOPK]):
        i, j, rank = spans[k]; L = j - i
        a, b = next(x for x in c.sents if x[0] <= i < x[1])
        hit = [x for x in range(a, b) if c.stem[x] in content]
        sh = [shape(c.tok[x]) for x in range(i, j)]
        d = min([min(abs(i - x), abs(j - 1 - x)) for x in hit] or [50])
        cov = sum(q1.ST.w(w) for w in content & set(c.stem[a:b])) / total
        F.append([s[k], s[k] - s[order[0]], n, prob[k], starts[i], ends[j], mass[i:j].mean(), mass[i:j].min(), text[' '.join(c.low[i:j])],
                  L, rank, cov, ranked[0][0] / total, (ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0)) / total, missing,
                  WHS.index(wh) if wh in WHS else -1, SHS.index(sh[0]), SHS.index(sh[-1]), sum(x in ('Cap', 'ALL') for x in sh) / L,
                  sum(x in ('num', 'year') for x in sh) / L, sum(c.stem[x] in content for x in range(i, j)) / L, min(d, 50), len(content),
                  sum(q1.ST.w(c.stem[x]) for x in range(i, j) if c.low[x] not in STOP) / L,
                  float(i > 0 and c.low[i - 1] in qt), float(j < len(c.tok) and c.low[j] in qt),
                  float(focus != '-' and stem(focus) in c.stem[max(a, i - 4):i]), s[order[0]] - s[order[min(5, len(order) - 1)]]])
        texts.append(c.span(i, j))
    return texts, np.array(F, np.float32)

def forest(X, y, leaf=20, trees=300):
    return ExtraTreesRegressor(trees, min_samples_leaf=leaf, max_features=0.6, max_samples=0.7, bootstrap=True, random_state=0, n_jobs=NPROC).fit(X, y)

def rerank(rr, out):
    """Best candidate per question by re-ranker, plus answerability features."""
    X = np.concatenate([F for _, F in out if len(F)]); p = rr.predict(X)
    preds, D, o = [], [], 0
    for texts, F in out:
        if not len(F): preds.append(''); D.append(np.zeros(len(D_names))); continue
        q = p[o:o + len(F)]; o += len(F); k = int(q.argmax()); top = np.sort(q)[::-1]
        preds.append(texts[k])
        D.append(np.concatenate([[q[k], top[0] - top[min(1, len(top) - 1)], q.sum()], F[k]]))
    return preds, np.array(D, np.float32)
D_names = range(31)

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        tr, ev = load(CAT, ds, 'train'), load(CAT, ds, 'validation')
        q1.ST = q2.ST = Stats(tr)
        q2.CL = clusters(tr); q2.RICH = True; q2.NNEG = 40
        rows = list(tr); random.Random(1).shuffle(rows)
        n = len(rows); v2 = ds == 'squad_v2'
        a = int(n * (0.75 if v2 else 0.85)); b = int(n * 0.92) if v2 else n
        rank_rows, rr_rows, null_rows, th_rows = rows[:a], rows[a:b], rows[b:int(n * 0.96)] if v2 else [], rows[int(n * 0.96):] if v2 else []
        dv = [r for r in rr_rows if r['answers']['text']][:2000]
        best = None
        for alpha in (4.0, 12.0, 36.0):
            q2.fit_ranker(rank_rows[:40000], alpha=alpha)
            f = np.mean([f1_em(p, r['answers']['text'])[0] for (p, _), r in zip(q2.run(dv, q2.predict_one), dv)])
            print('alpha', alpha, 'dev f1', f, flush=True)
            if best is None or f > best[0]: best = (f, alpha)
        q2.fit_ranker(rank_rows, alpha=best[1])
        sub = [r for r in rr_rows if r['answers']['text']]
        out = q2.run(sub, topk)
        X = np.concatenate([F for _, F in out if len(F)])
        y = np.array([f1_em(t, r['answers']['text'])[0] for (ts, F), r in zip(out, sub) for t in ts], np.float32)
        rr = forest(X, y)
        preds, D = rerank(rr, q2.run(ev, topk))
        if v2:
            def data(rs):
                p, D_ = rerank(rr, q2.run(rs, topk)); return p, D_
            _, Dn = data(null_rows)
            yn = np.array([float(bool(r['answers']['text'])) for r in null_rows])
            nm = forest(Dn, yn, leaf=10)
            pt, Dt = data(th_rows); s = nm.predict(Dt)
            f = lambda t: np.mean([f1_em(p if v >= t else '', r['answers']['text'])[0] for p, v, r in zip(pt, s, th_rows)])
            th = max(np.arange(0.1, 0.9, 0.02), key=f)
            print('null dev f1', f(th), 'th', th, flush=True)
            preds = [p if v >= th else '' for p, v in zip(preds, nm.predict(D))]
        report(3, ds, preds, ev, len(tr), f'Richer ridge span ranker with train-only PPMI-SVD word classes (train-dev alpha={best[1]}), ExtraTrees re-ranker on top-{TOPK}' + ('; ExtraTrees answerability + train-dev threshold' if v2 else ''), t0)

if __name__ == '__main__':
    main()
