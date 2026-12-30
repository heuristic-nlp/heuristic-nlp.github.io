"""Iter 1: idf-overlap sentence choice + log-odds of answer shape given question type; count-based, no gradients."""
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
import string
from multiprocessing import Pool
CAT = 'extractive_qa'
C = collections.Counter
TK = re.compile(r"\w+|[^\w\s]")
STOP = set('a an the of in on at to for and or is was were are be been did do does by with from as that which who whom what when where why how many much it its his her their has have had this these those \' s , . ? " ( ) -'.split())
ART, PUN = re.compile(r'\b(a|an|the)\b'), set(string.punctuation)
def norm(s): return ' '.join(ART.sub(' ', ''.join(c for c in s.lower() if c not in PUN)).split())
def score(p, golds):
    golds = golds or ['']; best = (0., 0.); a = norm(p)
    for g in golds:
        g = norm(g); x, y = a.split(), g.split(); em = float(a == g)
        if not x or not y: f = float(x == y)
        else:
            c = sum((C(x) & C(y)).values()); f = 2 * c / (len(x) + len(y))
        best = (max(best[0], f), max(best[1], em))
    return best
def qtype(q):
    for i, w in enumerate(q):
        if w in ('who', 'whom', 'whose', 'when', 'where', 'why'): return w
        if w in ('how', 'what', 'which'): return w + ' ' + (q[i + 1] if i + 1 < len(q) else '')
    return 'other'
def sh(w): return 'Y' if re.fullmatch(r'1\d\d\d|20\d\d', w) else 'd' if w.isdigit() else 'C' if w[0].isupper() else w if w.lower() in STOP else 'l'
def sig(t): return ' '.join(sh(w) for w in t[:5]) + str(len(t))

def fit(tr):
    df, A, B = C(), collections.defaultdict(C), C(); seen = set()
    for r in tr:
        if r['context'] not in seen:
            seen.add(r['context']); t = TK.findall(r['context']); df.update({w.lower() for w in t})
            for n in range(1, 6):
                for i in range(0, len(t) - n + 1, 3): B[sig(t[i:i + n])] += 1
        q = qtype(TK.findall(r['question'].lower()))
        for a in r['answers']['text'][:1]:
            a = TK.findall(a)
            if 0 < len(a) <= 5:
                for k in (q, q.split()[0], ''): A[k][sig(a)] += 1
    N = len(seen); return {w: math.log(N / c) for w, c in df.items()}, dict(A), B, sum(B.values()), math.log(N)

def predict(r):
    idf, A, B, nb, mx = M; c = r['context']; q = TK.findall(r['question'].lower()); Q = {w for w in q if w not in STOP}
    k = qtype(q); T = [(m.group(), m.start(), m.end()) for m in TK.finditer(c)]; n = len(T)
    if not n: return '', -99
    L = [t[0].lower() for t in T]; sid = [0] * n
    for i in range(1, n): sid[i] = sid[i - 1] + (T[i - 1][0] in '.?!' and T[i][1] > T[i - 1][2])
    S = collections.defaultdict(set)
    for w, s in zip(L, sid):
        if w in Q: S[s].add(w)
    ss = {s: sum(idf.get(w, mx) for w in ws) for s, ws in S.items()}; tot = sum(idf.get(w, mx) for w in Q) or 1
    hit = [i for i in range(n) if L[i] in Q]; best = ('', -99.)
    for i in range(n):
        if L[i] in Q or L[i] in STOP: continue
        for j in range(i, min(n, i + 5)):
            if L[j] in Q or sid[j] != sid[i]: break
            if L[j] in STOP: continue
            g = sig([t[0] for t in T[i:j + 1]]); p = (B[g] + 1) / nb
            for key in ('', k.split()[0], k):
                a = A.get(key)
                if a: s = sum(a.values()); p = (a[g] + 20 * p) / (s + 20)
            near = min([min(abs(h - i), abs(h - j)) for h in hit] or [50])
            v = math.log(p) - math.log((B[g] + 1) / nb) + 6 * ss.get(sid[i], 0) / tot - 0.05 * near
            if v > best[1]: best = (c[T[i][1]:T[j][2]], v)
    return best

def run(R):
    with Pool(8) as p: return p.map(predict, R, chunksize=100)

def main(ds):
    global M
    t0 = time.time(); tr, te = load(CAT, ds, 'train'), load(CAT, ds, 'validation'); th = -1e9
    if ds == 'squad_v2':     # threshold from an internal split by article title
        ti = sorted({r['title'] for r in tr}); random.Random(0).shuffle(ti); dv = set(ti[:40])
        M = fit([r for r in tr if r['title'] not in dv]); D = [r for r in tr if r['title'] in dv]
        # re-weight to a balanced answerable/unanswerable mix is avoided: the train mix is used as is
        P = run(D); sc = sorted((v, score(p, r['answers']['text'])[0] - (not r['answers']['text'])) for (p, v), r in zip(P, D))
        cur = best = sum(x[1] for x in sc)
        for v, d in sc:
            cur -= d
            if cur > best: best, th = cur, v
    M = fit(tr); P = [p if v > th else '' for p, v in run(te)]
    s = [score(p, r['answers']['text']) for p, r in zip(P, te)]
    save(1, CAT, ds, 'Idf sentence overlap + question-type/answer-shape log-odds', 'validation', len(tr), len(te),
         {'f1': 100 * sum(x[0] for x in s) / len(s), 'em': 100 * sum(x[1] for x in s) / len(s)}, t0)

for d in sys.argv[1:] or ['squad_v1', 'squad_v2', 'adversarial_qa']:
    main(d)
