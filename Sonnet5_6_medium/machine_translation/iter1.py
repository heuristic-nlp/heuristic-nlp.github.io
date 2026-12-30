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
import gc
from sacrebleu.metrics import BLEU, CHRF
CAT = 'machine_translation'
SETS = ['multi30k_en_de', 'iwslt2017_en_de', 'opus_books_en_fr']
NPROC = 8
TOK_FR = re.compile(r"\d+(?:[.,]\d+)*|\w+['’](?=\w)|\.\.\.|\w+(?:-\w+)*|[^\w\s]")
TOK_EN = re.compile(r"\d+(?:[.,]\d+)*|\w+(?=n['’]t\b)|n['’]t\b|['’](?:s|re|ve|ll|d|m)\b|\.\.\.|\w+(?:-\w+)*|[^\w\s]", re.I)
TOK_DE = re.compile(r"\d+(?:[.,]\d+)*|\.\.\.|\w+(?:-\w+)*|[^\w\s]")

def get(ds):
    """Returns (train_pairs, eval_pairs, target_lang, eval_split_name)."""
    if ds == 'multi30k_en_de':
        f = lambda r: (r['en'], r['de'])
    else:
        tl = 'fr' if ds == 'opus_books_en_fr' else 'de'
        f = lambda r: (r['translation']['en'], r['translation'][tl])
    if ds == 'opus_books_en_fr':
        rows = load(CAT, ds, 'train'); ix = json.load(open(f'{DATA}/{CAT}/{ds}/split_indices.json'))
        return [f(rows[i]) for i in ix['train']], [f(rows[i]) for i in ix['test']], 'fr', 'test'
    return [f(r) for r in load(CAT, ds, 'train')], [f(r) for r in load(CAT, ds, 'test')], 'de', 'test'

class Case:
    """Truecaser for sentence-initial tokens, learned from training non-initial positions."""
    def __init__(self, sents):
        c = collections.Counter(w for s in sents for w in s[1:])
        self.low = {w for w in {s[0] for s in sents if s} if w[:1].isupper() and c[w.lower()] > c[w]}
    def apply(self, s):
        for i, w in enumerate(s[:3]):
            if w[:1].isalpha():
                if w in self.low: s[i] = w.lower()
                break
        return s

def detok(toks):
    out = ''; glue = True; q = 0
    for t in toks:
        before = glue or t in (',', '.', ';', ':', '!', '?', ')', ']', '%', '...') or re.match(r"(?i)(n['’]t|['’](s|re|ve|ll|d|m))$", t)
        glue = t in ('(', '[') or (len(t) > 1 and t[-1] in "'’")
        if t == '"':
            if q % 2: before = True
            else: glue = True
            q += 1
        out += t if before else ' ' + t
    for i, ch in enumerate(out):
        if ch.isalpha(): return out[:i] + ch.upper() + out[i + 1:]
    return out

def prepare(ds):
    train, ev, tl, split = get(ds)
    rt = TOK_FR if tl == 'fr' else TOK_DE
    S = [TOK_EN.findall(a) for a, _ in train]; T = [rt.findall(b) for _, b in train]
    cs, ct = Case(S), Case(T)
    S = [cs.apply(s) for s in S]; T = [ct.apply(t) for t in T]
    E = [cs.apply(TOK_EN.findall(a)) for a, _ in ev]
    return S, T, E, [b for _, b in ev], split

class Align:
    """Vectorised EM for IBM model 1, optionally followed by a diagonal position prior (IBM-2 style)."""
    def __init__(self, S, T, it1=5, it2=5, stem=6, lam=4.0, p0=0.08):
        vs, vt = {'<null>': 0}, {}
        def ids(s, v): return [v.setdefault(w.lower()[:stem], len(v)) for w in s]
        self.keep = [k for k in range(len(S)) if 0 < len(S[k]) <= 80 and 0 < len(T[k]) <= 80]
        si = [ids(S[k], vs) for k in self.keep]; ti = [ids(T[k], vt) for k in self.keep]
        I = np.array([len(x) for x in si]); J = np.array([len(x) for x in ti])
        cells = (I + 1) * J; n = int(cells.sum()); ng = int(J.sum())
        key = np.empty(n, np.int64); prior = np.empty(n, np.float32); width = np.repeat(I + 1, J)
        p = 0; V = len(vt)
        for a, b in zip(si, ti):
            i, j = len(a), len(b)
            A = np.array([0] + a, np.int64); B = np.array(b, np.int64)
            key[p:p + (i + 1) * j] = (A[None, :] * V + B[:, None]).ravel()
            pr = np.exp(-lam * np.abs(np.arange(1, i + 1)[None, :] / i - np.arange(1, j + 1)[:, None] / j))
            pr = (1 - p0) * pr / pr.sum(1, keepdims=True)
            prior[p:p + (i + 1) * j] = np.concatenate([np.full((j, 1), p0), pr], 1).ravel()
            p += (i + 1) * j
        uniq, pid = np.unique(key, return_inverse=True); del key
        pid = pid.astype(np.int32)
        src = (uniq // V).astype(np.int64)
        group = np.repeat(np.arange(ng, dtype=np.int32), width)
        start = np.concatenate([[0], np.cumsum(width)[:-1]])
        Tt = np.full(len(uniq), 1.0 / V, np.float32)
        for it in range(it1 + it2):
            P = Tt[pid]
            if it >= it1: P *= prior
            P /= np.add.reduceat(P, start)[group]
            cnt = np.bincount(pid, P, len(uniq)); del P
            tot = np.bincount(src, cnt, len(vs))
            Tt = (cnt / (tot[src] + 1e-12)).astype(np.float32)
        P = Tt[pid]
        if it2: P *= prior
        mx = np.maximum.reduceat(P, start)
        hit = np.flatnonzero(P == mx[group])
        _, first = np.unique(group[hit], return_index=True)
        best = hit[first] - start
        self.links = []
        o = 0
        for j in J:
            self.links.append([(int(best[o + y]) - 1, y) for y in range(j) if best[o + y] > 0]); o += int(j)
        self.vs, self.vt = vs, vt

def evaluate(it, ds, hyps, refs, split, ntr, method, t0):
    save(it, CAT, ds, method, split, ntr, len(refs), {'bleu': BLEU().corpus_score(hyps, [refs]).score, 'chrf': CHRF().corpus_score(hyps, [refs]).score}, t0)

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        S, T, E, refs, split = prepare(ds)
        al = Align(S, T, it1=6, it2=0, stem=50)
        c = collections.defaultdict(collections.Counter)
        for k, links in zip(al.keep, al.links):
            linked = collections.defaultdict(list)
            for i, j in links: linked[i].append(j)
            for i, w in enumerate(S[k]):
                js = linked.get(i)
                c[w][T[k][js[0]] if js else ''] += 1
        table = {w: v.most_common(1)[0][0] for w, v in c.items()}
        hyps = [detok([t for t in (table.get(w, w) for w in s) if t]) for s in E]
        evaluate(1, ds, hyps, refs, split, len(S), 'IBM Model 1 (EM) dictionary, monotone word-by-word translation', t0)

if __name__ == '__main__':
    main()
