"""Iter 2: closed-form ridge token classifier on sparse contextual features + Viterbi with tag-transition log-probs."""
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
import numpy as np, scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from seqeval.metrics import f1_score
CAT = 'sequence_labeling'
C = collections.Counter
# lambda, emission scale, transition weight, O offset: chosen on an internal split of train (--dev)
HP = {'conll2003': (1., 14., 1., 0.), 'ud_ewt_pos': (1., 14., 1., 0.), 'wnut17': (5., 8., .5, -2.)}
MAXF = 40000

def shape(w):
    s = re.sub(r'[A-Z]', 'X', re.sub(r'[a-z]', 'x', re.sub(r'\d', 'd', w))); return re.sub(r'(.)\1+', r'\1\1', s)
def feats(s):
    L = ['<s>', '<s>'] + [w.lower() for w in s] + ['</s>', '</s>']; H = ['<', '<'] + [shape(w) for w in s] + ['>', '>']; O = []
    allcap = sum(w.isupper() for w in s) > .6 * len(s)
    for i, w in enumerate(s):
        j = i + 2; l = L[j]
        f = ['b', 'W=' + w, 'w=' + l, 'h=' + H[j], f'cap{w[:1].isupper()}{i == 0}{allcap}', 'w-1=' + L[j - 1], 'w+1=' + L[j + 1], 'w-2=' + L[j - 2], 'w+2=' + L[j + 2],
             'h-1=' + H[j - 1], 'h+1=' + H[j + 1], 'h3=' + H[j - 1] + ' ' + H[j] + ' ' + H[j + 1], 'hh-=' + H[j - 2] + H[j - 1] + ' ' + H[j], 'hh+=' + H[j] + ' ' + H[j + 1] + H[j + 2],
             'b-=' + L[j - 1] + ' ' + l, 'b+=' + l + ' ' + L[j + 1], 'c=' + L[j - 1] + ' ' + L[j + 1], 'h-w=' + H[j] + ' ' + L[j - 1], 'h+w=' + H[j] + ' ' + L[j + 1],
             's-1=' + L[j - 1][-3:], 's+1=' + L[j + 1][-3:], 'ss=' + L[j - 1][-2:] + ' ' + l[-3:], 'ss+=' + l[-3:] + ' ' + L[j + 1][-2:]]
        for k in range(1, 6):
            if len(l) >= k: f += [f's{k}=' + l[-k:], f'p{k}=' + l[:k]]
        f += ['g=' + (' ' + l + ' ')[k:k + 4] for k in range(max(1, len(l) - 1))]
        O.append(f)
    return O

class Ridge:
    def __init__(s, lam, maxf=MAXF): s.lam, s.maxf = lam, maxf
    def mat(s, F):
        ip, ix = [0], []
        for f in F: ix += sorted({s.v[x] for x in f if x in s.v}); ip.append(len(ix))
        return sp.csr_matrix((np.ones(len(ix), np.float32), ix, ip), (len(F), len(s.v)))
    def fit(s, F, y, k):
        c = C(x for f in F for x in set(f)); s.v = {x: i for i, (x, n) in enumerate(c.most_common(s.maxf)) if n > 1}
        X = s.mat(F); Y = np.eye(k, dtype=np.float32)[y]; G = (X.T @ X).toarray()
        G[np.diag_indices(len(G))] += s.lam
        s.w = cho_solve(cho_factor(G, lower=True, overwrite_a=True, check_finite=False), X.T @ Y, check_finite=False); return s
    def score(s, F): return s.mat(F) @ s.w

def trans(T, k):
    A = np.full((k + 1, k + 1), .02)
    for t in T:
        for a, b in zip([k] + list(t), list(t) + [k]): A[a, b] += 1
    return np.log(A / A.sum(1, keepdims=True)) - np.log(A.sum(0) / A.sum())   # transition PMI

def viterbi(E, A, bad):
    k = E.shape[1]; A = A + bad; d = A[k, :k] + E[0]; B = []
    for e in E[1:]:
        m = d[:, None] + A[:k, :k]; b = m.argmax(0); B.append(b); d = m[b, range(k)] + e
    x = int((d + A[:k, k]).argmax()); o = [x]
    for b in reversed(B): x = int(b[x]); o.append(x)
    return o[::-1]
def illegal(tags):
    k = len(tags); B = np.zeros((k + 1, k + 1))
    for j, t in enumerate(tags):
        if t[:2] == 'I-':
            for i in range(k + 1):
                if i == k or tags[i][2:] != t[2:] or tags[i] == 'O': B[i, j] = -50
    return B

def data(ds, split):
    R = load(CAT, ds, split)
    if ds == 'ud_ewt_pos': return [(r['tokens'], r['upos']) for r in R if r['tokens']]
    n = json.load(open(f'{ROOT}/benchmark/{CAT}/{ds}/metadata.json'))['label_schemas']['ner_tags']['names']
    return [(r['tokens'], [n[t] for t in r['ner_tags']]) for r in R if r['tokens']]

def decode(E, L, A, bad, tags, hp):
    _, sc, tw, off = hp; o = np.zeros(len(tags)); o[tags.index('O') if 'O' in tags else 0] = off if 'O' in tags else 0
    P, p = [], 0
    for n in L: P.append([tags[i] for i in viterbi(sc * E[p:p + n] + o, tw * A, bad)]); p += n
    return P
def metric(ds, Y, P):
    m = {'token_accuracy': 100 * np.mean([a == b for p, y in zip(P, Y) for a, b in zip(p, y)])}
    return m if ds == 'ud_ewt_pos' else {'entity_f1': 100 * f1_score(Y, P), **m}

def main(ds, dev):
    t0 = time.time(); tr = data(ds, 'train')
    if dev: n = len(tr) * 85 // 100; tr, te = tr[:n], tr[n:]
    else: te = data(ds, 'test')
    tags = sorted({t for _, ts in tr for t in ts}); ix = {t: i for i, t in enumerate(tags)}; k = len(tags)
    F = [f for s, _ in tr for f in feats(s)]; y = [ix[t] for _, ts in tr for t in ts]; G = [f for s, _ in te for f in feats(s)]
    A, bad = trans([[ix[t] for t in ts] for _, ts in tr], k), illegal(tags); Y = [t for _, t in te]; L = [len(s) for s, _ in te]
    if dev:
        for lam in (1., 5.):
            E = Ridge(lam, 20000).fit(F, y, k).score(G); R = []
            for sc in (4., 8., 14.):
                for tw in (.5, 1.):
                    for off in ((0.,) if ds == 'ud_ewt_pos' else (0., -1., -2.)):
                        R.append((round(list(metric(ds, Y, decode(E, L, A, bad, tags, (0, sc, tw, off))).values())[0], 2), lam, sc, tw, off))
            print('DEV', ds, sorted(R, reverse=True)[:5], round(time.time() - t0), flush=True)
        return
    E = Ridge(HP[ds][0]).fit(F, y, k).score(G)
    save(2, CAT, ds, 'Closed-form ridge token classifier on contextual sparse features + Viterbi', 'test', len(tr), len(te), metric(ds, Y, decode(E, L, A, bad, tags, HP[ds])), t0)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['conll2003', 'ud_ewt_pos', 'wnut17']: main(d, '--dev' in sys.argv)
