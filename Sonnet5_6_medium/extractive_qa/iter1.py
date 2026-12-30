import json, os, re, sys, time, math, random, collections
import numpy as np
import scipy.sparse as sp
ROOT = '/path/to/heuristic-nlp'
DATA = ROOT + '/benchmark'
ME = ROOT + '/Sonnet5_6_medium'

def load(cat, ds, split):
    with open(f'{DATA}/{cat}/{ds}/{split}.jsonl', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

def meta(cat, ds):
    return json.load(open(f'{DATA}/{cat}/{ds}/metadata.json'))

def save(it, cat, ds, method, split, ntr, nev, metrics, t0):
    d = f'{ME}/results/iter{it}'
    os.makedirs(d, exist_ok=True)
    r = dict(iteration=it, category=cat, dataset=ds, method=method, eval_split=split,
             num_train=ntr, num_eval=nev, metrics={k: round(float(v), 5) for k, v in metrics.items()},
             elapsed_sec=round(time.time() - t0, 1))
    json.dump(r, open(f'{d}/{cat}__{ds}.json', 'w'), indent=2)
    print(json.dumps(r), flush=True)

def ridge(X, Y, alpha=1.0, maxd=30000):
    """Ridge regression solved exactly by one Cholesky factorisation (no iterative or gradient solver).
    n <= maxd: dual form on all features. Otherwise: primal form; the most correlated features are kept as is, all others are signed-hashed into the remaining columns."""
    from scipy.linalg import cho_factor, cho_solve
    X = X.tocsr().astype(np.float32)
    Y = np.asarray(Y, np.float32)
    if Y.ndim == 1: Y = Y[:, None]
    n, D = X.shape
    df = np.bincount(X.indices, minlength=D)
    act = np.flatnonzero(df)
    W = np.zeros((D, Y.shape[1]), np.float32)
    if n <= maxd and len(act) > n:
        Xa = X[:, act].tocsc()
        freq = np.diff(Xa.indptr) > max(50, n // 50)
        K = np.zeros((n, n))
        F = np.flatnonzero(freq)
        for s in range(0, len(F), 4000):
            B = Xa[:, F[s:s + 4000]].toarray()
            K += B @ B.T
        R = Xa[:, np.flatnonzero(~freq)].tocsr(); Rt = R.T.tocsr()
        for s in range(0, n, 4000):
            K[s:s + 4000] += (R[s:s + 4000] @ Rt).toarray()
        K[np.diag_indices(n)] += alpha
        A = cho_solve(cho_factor(K, overwrite_a=True, check_finite=False), Y.astype(np.float64), check_finite=False)
        W[act] = Xa.T @ A.astype(np.float32)
        return W
    P_ = None
    if len(act) > maxd:
        XtY = X.T @ (Y - Y.mean(0))
        sq = np.asarray(X.multiply(X).sum(0)).ravel()
        score = np.abs(XtY).max(1)[act] / np.sqrt(sq[act] + alpha)
        order = act[np.argsort(-score, kind='stable')]
        head, tail = order[:maxd * 2 // 3], order[maxd * 2 // 3:]
        nb = maxd - len(head)
        rs = np.random.RandomState(0)
        rows = np.concatenate([head, tail])
        cols = np.concatenate([np.arange(len(head)), len(head) + rs.randint(0, nb, len(tail))])
        sign = np.concatenate([np.ones(len(head)), rs.choice([-1.0, 1.0], len(tail))]).astype(np.float32)
        P_ = sp.csr_matrix((sign, (rows, cols)), shape=(D, maxd))
        Xa = (X @ P_).tocsr()
        act = np.arange(maxd)
    else:
        Xa = X[:, act].tocsr()
    B = np.asarray(Xa.T @ Y, np.float64)
    G = np.zeros((len(act), len(act)), order='F')
    step = max(1, n // 12)
    for s in range(0, n, step):
        C = Xa[s:s + step].astype(np.float64)
        P = (C.T.tocsr() @ C).tocoo()
        G[P.row, P.col] += P.data
        del P
    G[np.diag_indices(len(act))] += alpha
    w = cho_solve(cho_factor(G, overwrite_a=True, check_finite=False), B, check_finite=False).astype(np.float32)
    if P_ is not None: return np.asarray(P_ @ w, np.float32)
    W[act] = w
    return W
import string
from multiprocessing import Pool
CAT = 'extractive_qa'
SETS = ['squad_v1', 'squad_v2', 'adversarial_qa']
NPROC = 8
TOK = re.compile(r"\d+(?:[.,]\d+)*|\w+|[^\w\s]")
STOP = set("the a an of in on at to for by with from and or is are was were be been being do does did what which who whom whose when where why how many much that this these those it its as his her their he she they has have had can could will would may might there s".split())
MONTHS = set("january february march april may june july august september october november december".split())
ST = None

def normalize(s):
    s = ''.join(c for c in s.lower() if c not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())

def f1_em(pred, golds):
    p = normalize(pred); best = (0.0, 0.0)
    for g in golds or ['']:
        g = normalize(g); a, b = p.split(), g.split()
        if not a or not b: f = float(a == b)
        else:
            n = sum((collections.Counter(a) & collections.Counter(b)).values())
            f = 2 * n / (len(a) + len(b)) if n else 0.0
        best = (max(best[0], f), max(best[1], float(p == g)))
    return best

def stem(w):
    for suf in ('ing', 'ed', 'es', 's'):
        if len(w) > len(suf) + 2 and w.endswith(suf): return w[:-len(suf)]
    return w

class Ctx:
    def __init__(self, text):
        self.text = text
        ms = list(TOK.finditer(text))
        self.tok = [m.group() for m in ms]; self.s = [m.start() for m in ms]; self.e = [m.end() for m in ms]
        self.low = [t.lower() for t in self.tok]; self.stem = [stem(t) for t in self.low]
        self.sents = []; a = 0; n = len(self.tok)
        for i, t in enumerate(self.tok):
            if t in '.?!' and i + 1 < n and (self.tok[i + 1][0].isupper() or self.tok[i + 1][0] in '"\'0123456789') and i - a > 3:
                self.sents.append((a, i + 1)); a = i + 1
        if a < n: self.sents.append((a, n))
    def span(self, i, j): return self.text[self.s[i]:self.e[j - 1]]

CACHE = {}
def ctx(text):
    c = CACHE.get(text)
    if c is None:
        if len(CACHE) > 3000: CACHE.clear()
        c = CACHE[text] = Ctx(text)
    return c

class Stats:
    def __init__(self, rows):
        seen = {r['context'] for r in rows}
        df = collections.Counter()
        n = 0
        for t in seen:
            c = Ctx(t)
            for a, b in c.sents: df.update(set(c.stem[a:b])); n += 1
        self.idf = {w: math.log(n / v) for w, v in df.items()}; self.max = math.log(n)
    def w(self, x): return self.idf.get(x, self.max)

def question(q):
    t = [m.group().lower() for m in TOK.finditer(q)]
    wh, focus = 'other', '-'
    for i, w in enumerate(t):
        if w in ('who', 'whom', 'whose', 'when', 'where', 'why', 'what', 'which', 'how'):
            wh = w; nx = t[i + 1] if i + 1 < len(t) else '-'
            if w == 'how': wh = 'how_' + (nx if nx in ('many', 'much', 'long', 'old', 'far', 'tall', 'large', 'big') else 'x'); focus = t[i + 2] if i + 2 < len(t) else '-'
            elif w in ('what', 'which'): focus = nx if nx not in STOP else (t[i + 2] if i + 2 < len(t) and t[i + 2] not in STOP else nx)
            break
    content = {stem(w) for w in t if w not in STOP and w[0].isalnum()}
    return t, wh, focus, content

def rank_sents(c, content):
    sc = []
    for k, (a, b) in enumerate(c.sents):
        sc.append((sum(ST.w(w) for w in content & set(c.stem[a:b])) - 1e-3 * k, k))
    sc.sort(reverse=True)
    return sc

def shape(w):
    if w[0].isdigit():
        return 'year' if len(w) == 4 and w[:2] in ('10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20') else 'num'
    if w.lower() in MONTHS: return 'month'
    if w.isupper() and len(w) > 1: return 'ALL'
    if w[0].isupper(): return 'Cap'
    if not w[0].isalnum(): return 'punct'
    return 'low'

# ---------------- iteration 1: heuristic ----------------
def heuristic(row):
    c = ctx(row['context']); t, wh, focus, content = question(row['question'])
    ranked = rank_sents(c, content)
    score, k = ranked[0]; a, b = c.sents[k]
    cover = score / (sum(ST.w(w) for w in content) + 1e-9)
    anchors = [i for i in range(a, b) if c.stem[i] in content]
    def ok(i):
        w = c.tok[i]; sh = shape(w)
        if c.stem[i] in content or c.low[i] in STOP or sh == 'punct': return False
        if wh in ('when',): return sh in ('year', 'num', 'month')
        if wh in ('how_many', 'how_much', 'how_long', 'how_old', 'how_far', 'how_tall', 'how_large', 'how_big'): return sh == 'num'
        if wh in ('who', 'whom', 'whose', 'where'): return sh in ('Cap', 'ALL')
        return True
    def runs(cond):
        out, i = [], a
        while i < b:
            if cond(i):
                j = i
                while j < b and cond(j) and j - i < 6: j += 1
                out.append((i, j)); i = j
            else: i += 1
        return out
    cands = runs(ok) or runs(lambda i: c.stem[i] not in content and c.low[i] not in STOP and c.tok[i][0].isalnum())
    if not cands: return '', cover
    def dist(s):
        return min([min(abs(s[0] - x), abs(s[1] - 1 - x)) for x in anchors] or [0])
    i, j = min(cands, key=dist)
    return c.span(i, j), cover

def report(it, ds, preds, ev, ntr, method, t0):
    r = [f1_em(p, q['answers']['text']) for p, q in zip(preds, ev)]
    save(it, CAT, ds, method, 'validation', ntr, len(ev),
         {'f1': 100 * np.mean([x[0] for x in r]), 'exact_match': 100 * np.mean([x[1] for x in r])}, t0)

def main():
    global ST
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        tr, ev = load(CAT, ds, 'train'), load(CAT, ds, 'validation')
        ST = Stats(tr)
        th = -1.0
        if ds == 'squad_v2':
            dv = random.Random(0).sample(tr, 8000)
            out = [heuristic(r) for r in dv]
            th = max(np.arange(0, 1.0, 0.05), key=lambda t: np.mean([f1_em(p if cv >= t else '', r['answers']['text'])[0] for (p, cv), r in zip(out, dv)]))
        preds = [p if cv >= th else '' for p, cv in map(heuristic, ev)]
        report(1, ds, preds, ev, len(tr), 'IDF sentence retrieval + question-type span heuristics nearest to question words' + (f'; null if coverage<{th:.2f}' if ds == 'squad_v2' else ''), t0)

if __name__ == '__main__':
    main()
