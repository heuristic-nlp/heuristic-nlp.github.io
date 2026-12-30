import iter1 as q1
from iter1 import *
H = 1 << 22
MASK = H - 1
W = None
RICH = False
CL = []
BAD_FIRST = set([',', '.', ';', ':', '?', '!', ')', ']', 'and', 'or', 'of', 'is', 'was'])
BAD_LAST = set([',', '.', ';', ':', '?', '!', '(', '[', 'and', 'or', 'of', 'the', 'a', 'an', 'in', 'to', 'by', 'for', 'with'])
HARD = set(['.', ';', '?', '!', ':'])
MAXLEN = 10

def candidates(c, a, b):
    for i in range(a, b):
        if c.low[i] in BAD_FIRST: continue
        for j in range(i + 1, min(b, i + MAXLEN) + 1):
            last = c.low[j - 1]
            if last in HARD: break
            if last == ',' and not (j < b and c.tok[j][0].isdigit()): 
                if not (c.tok[j - 2][0].isupper() and j < b and c.tok[j][0].isupper()): break
                continue
            if last not in BAD_LAST: yield i, j

def feats(row, nsent=3, force=None):
    """Sparse features for every candidate span of the top sentences. Returns spans, indices, values, lengths."""
    c = ctx(row['context']); qt, wh, focus, content = question(row['question'])
    ranked = rank_sents(c, content)
    pick = [(r, k, sc) for r, (sc, k) in enumerate(ranked[:nsent])]
    if force is not None and all(k != force for _, k, _ in pick):
        pick += [(r, k, sc) for r, (sc, k) in enumerate(ranked) if k == force]
    total = sum(ST.w(w) for w in content) + 1e-9
    qbi = set(zip(qt, qt[1:])); qset = set(qt)
    spans, ind, val, lens = [], [], [], []
    tok, low, stm = c.tok, c.low, c.stem
    for rank, k, sc in pick:
        a, b = c.sents[k]; n = b - a
        hit = [stm[i] in content for i in range(a, b)]
        weight = [ST.w(stm[i]) if hit[i - a] else 0.0 for i in range(a, b)]
        cum = np.concatenate([[0], np.cumsum(weight)]).tolist()
        sh = [shape(tok[i]) for i in range(a, b)]
        cl = [[m.get(low[i], -1) for i in range(a, b)] for m in CL]
        left = [-1] * n; right = [99] * n; last = -100
        for x in range(n):
            if hit[x]: last = x
            left[x] = x - last
        last = 10 ** 9
        for x in range(n - 1, -1, -1):
            if hit[x]: last = x
            right[x] = last - x
        sr = min(rank, 3); cov = sc / total
        for i, j in candidates(c, a, b):
            x, y = i - a, j - a
            L = j - i
            pw = low[i - 1] if i > a else '<s>'; ppw = low[i - 2] if i > a + 1 else '<s>'
            nw = low[j] if j < b else '</s>'; nnw = low[j + 1] if j + 1 < b else '</s>'
            fw = low[i]; lw = low[j - 1]; fs = sh[x]; ls = sh[y - 1]
            caps = sum(1 for z in range(x, y) if sh[z] in ('Cap', 'ALL')); nums = sum(1 for z in range(x, y) if sh[z] in ('num', 'year'))
            kind = fs + '_' + ls + ('_C' if caps == L else '') + ('_N' if nums else '')
            lb = L if L < 5 else (6 if L < 8 else 9)
            dl = min(left[x - 1], 8) if x > 0 else 9
            dr = min(right[y], 8) if y < n else 9
            nin = sum(1 for z in range(x, y) if hit[z])
            F = [(1, wh, kind), (2, wh, lb), (3, wh, pw), (4, wh, nw), (5, wh, ppw, pw), (6, wh, nw, nnw), (7, wh, fs, ls, lb),
                 (8, wh, focus, kind), (9, wh, focus, pw), (10, pw), (11, nw), (12, fw), (13, lw), (14, wh, fw), (15, wh, lw),
                 (16, sr), (17, wh, dl), (18, wh, dr), (19, min(nin, 3), lb), (20, pw in qset, ppw in qset), (21, nw in qset, nnw in qset),
                 (22, (ppw, pw) in qbi, (nw, nnw) in qbi), (23, focus != '-' and stem(focus) in stm[max(a, i - 3):i]),
                 (24, focus != '-' and stem(focus) in stm[j:min(b, j + 3)]), (25, focus != '-' and stem(focus) in stm[i:j])]
            for o, m in enumerate(cl):
                pc = m[x - 1] if x > 0 else -2; nc = m[y] if y < n else -3
                F += [(30 + o, wh, m[x]), (40 + o, wh, m[y - 1]), (50 + o, wh, pc), (60 + o, wh, nc), (70 + o, m[x], m[y - 1])]
                if RICH:
                    F += [(80 + o, wh, pc, m[x]), (90 + o, wh, m[y - 1], nc)]
                    if focus != '-': F.append((100 + o, CL[o].get(focus, -1), m[y - 1]))
            if RICH:
                F += [(110, wh, pw, fs), (111, wh, ls, nw), (112, focus, fw), (113, focus, lw), (114, focus, pw), (115, focus, nw), (116, wh, fw, lb)]
                if L <= 3: F.append((117, wh, ' '.join(low[i:j])))
                if len(qt) > 1: F += [(118, qt[0], qt[1], kind), (119, qt[-2], pw), (120, qt[-2], nw)]
            v = [1.0] * len(F)
            w3 = cum[x] - cum[max(0, x - 3)]; w10 = cum[x] - cum[max(0, x - 10)]; r3 = cum[min(n, y + 3)] - cum[y]; r10 = cum[min(n, y + 10)] - cum[y]
            inside = cum[y] - cum[x]
            num = (cov, w3 / total, w10 / total, r3 / total, r10 / total, inside / total, (cum[n] - inside) / total,
                   1.0 / (1 + dl), 1.0 / (1 + dr), L / 10, caps / L, nums / L, nin / L, float(rank == 0), x / n)
            for z, value in enumerate(num):
                F.append((200, z)); v.append(value * 2)
                if z < 7: F.append((201, wh, z)); v.append(value)
            spans.append((i, j, rank)); lens.append(len(F)); val.extend(v)
            ind.extend([hash(f) & MASK for f in F])
    return c, spans, np.array(ind, np.int32), np.array(val, np.float32), np.array(lens, np.int64)

def make_train(row):
    golds = row['answers']['text']
    if not golds: return None
    c = ctx(row['context']); start = row['answers']['answer_start'][0]
    gk = next((k for k, (a, b) in enumerate(c.sents) if c.s[a] <= start < (c.s[b] if b < len(c.tok) else 10 ** 9)), None)
    c, spans, ind, val, lens = feats(row, 2, gk)
    if not spans: return None
    gt = set(normalize(golds[0]).split())
    ng = [normalize(g) for g in golds]
    y = np.zeros(len(spans), np.float32); pos = []; part = []; neg = []
    for k, (i, j, _) in enumerate(spans):
        low = c.low[i:j]
        if not gt & set(low): neg.append(k); continue
        p = normalize(c.span(i, j))
        if p in ng: y[k] = 1.0; pos.append(k)
        else:
            y[k] = 0.6 * f1_em(p, golds)[0]; (part if y[k] > 0 else neg).append(k)
    rnd = random.Random(row['id'])
    keep = pos[:3] + rnd.sample(part, min(5, len(part))) + rnd.sample(neg, min(NNEG, len(neg)))
    off = np.concatenate([[0], np.cumsum(lens)])
    return (np.concatenate([ind[off[k]:off[k + 1]] for k in keep]), np.concatenate([val[off[k]:off[k + 1]] for k in keep]),
            lens[keep], y[keep])

NNEG = 30

def fit_ranker(rows, alpha=8.0):
    global W
    with Pool(NPROC) as p:
        out = [o for o in p.map(make_train, rows, chunksize=200) if o is not None]
    ind = np.concatenate([o[0] for o in out]); val = np.concatenate([o[1] for o in out])
    ptr = np.concatenate([[0], np.cumsum(np.concatenate([o[2] for o in out]))])
    y = np.concatenate([o[3] for o in out]); del out
    X = sp.csr_matrix((val, ind, ptr), shape=(len(y), H))
    print('rows', X.shape[0], 'nnz', X.nnz, flush=True)
    W = ridge(X, y - y.mean(), alpha=alpha)[:, 0]

def score(row):
    c, spans, ind, val, lens = feats(row, 3)
    if not spans: return c, spans, np.zeros(0)
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return c, spans, np.add.reduceat(W[ind] * val, start)

def predict_one(row):
    c, spans, s = score(row)
    if not spans: return '', np.zeros(5)
    k = int(s.argmax()); i, j, rank = spans[k]
    _, _, _, content = question(row['question'])
    a, b = c.sents[rank_sents(c, content)[0][1]]
    have = set(c.stem)
    total = sum(ST.w(w) for w in content) + 1e-9
    top = np.sort(s)[::-1]
    dense = np.array([s[k], top[0] - top[min(4, len(top) - 1)], sum(ST.w(w) for w in content & set(c.stem[a:b])) / total,
                      sum(ST.w(w) for w in content - have) / total, max([ST.w(w) for w in content - have] or [0]) / 10])
    return c.span(i, j), dense

def run(rows, fn):
    with Pool(NPROC) as p:
        return p.map(fn, rows, chunksize=50)

def null_model(dv):
    """Linear least-squares answerability score + threshold, chosen on held-out train questions."""
    out = run(dv, predict_one)
    n = len(dv) // 2
    D = np.array([np.append(d, 1.0) for _, d in out]); y = np.array([float(bool(r['answers']['text'])) for r in dv])
    coef = np.linalg.lstsq(D[:n], y[:n], rcond=None)[0]
    s = D[n:] @ coef
    def f(t): return np.mean([f1_em(p if v >= t else '', r['answers']['text'])[0] for (p, _), v, r in zip(out[n:], s, dv[n:])])
    th = max(np.arange(0.1, 0.9, 0.02), key=f)
    print('null dev f1', f(th), 'th', th, flush=True)
    return coef, th

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        tr, ev = load(CAT, ds, 'train'), load(CAT, ds, 'validation')
        q1.ST = globals()['ST'] = Stats(tr)
        rows = list(tr); random.Random(0).shuffle(rows)
        null = None
        if ds == 'squad_v2':
            nd = 8000
            fit_ranker(rows[nd:]); null = null_model(rows[:nd])
        fit_ranker(rows)
        out = run(ev, predict_one)
        if null:
            coef, th = null
            preds = [p if np.append(d, 1.0) @ coef >= th else '' for p, d in out]
        else: preds = [p for p, _ in out]
        report(2, ds, preds, ev, len(tr), 'Linear least-squares (ridge, closed-form Cholesky) span ranker over hashed question-type x span/context features, top-3 sentences' + ('; least-squares null classifier, train-dev threshold' if null else ''), t0)

if __name__ == '__main__':
    main()
