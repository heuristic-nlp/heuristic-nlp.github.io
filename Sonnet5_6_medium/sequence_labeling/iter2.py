from iter1 import *
import zlib
H = 1 << 22

def h(s): return zlib.crc32(s.encode('utf-8', 'ignore')) & (H - 1)

def base_feats(x, i, extra=None):
    n = len(x)
    def w(j): return x[j] if 0 <= j < n else '<s>'
    c = w(i); l = c.lower(); p = w(i - 1).lower(); nx = w(i + 1).lower()
    f = ['b', 'w=' + c, 'l=' + l, 'sh=' + shape(c), 'p=' + p, 'n=' + nx, 'pp=' + w(i - 2).lower(), 'nn=' + w(i + 2).lower(),
         'pw=' + p + '|' + l, 'wn=' + l + '|' + nx, 'pn=' + p + '|' + nx, 'psh=' + shape(w(i - 1)), 'nsh=' + shape(w(i + 1)),
         'shs=%s|%s|%s' % (shape(w(i - 1)), shape(c), shape(w(i + 1))), 'first=%d%d' % (i == 0, c[:1].isupper())]
    for k in (1, 2, 3, 4):
        f.append('s%d=%s' % (k, l[-k:])); f.append('pre%d=%s' % (k, l[:k]))
    f.append('ps3=' + p[-3:]); f.append('ns3=' + nx[-3:])
    if c.startswith('@'): f.append('at')
    if c.startswith('#'): f.append('hash')
    if c.lower().startswith('http'): f.append('url')
    if extra: f += extra(x, i)
    return f

def matrix(sents, extra=None):
    ind, ptr = [], [0]
    for k, x in enumerate(sents):
        ex = extra(k) if extra else None
        for i in range(len(x)):
            ind.extend(h(s) for s in base_feats(x, i, ex)); ptr.append(len(ind))
    return sp.csr_matrix((np.ones(len(ind), np.float32), np.array(ind, np.int32), np.array(ptr, np.int64)), shape=(len(ptr) - 1, H))

def onehot(data, tags):
    ix = {t: i for i, t in enumerate(tags)}
    y = np.array([ix[t] for _, ys in data for t in ys])
    Y = np.zeros((len(y), len(tags)), np.float32); Y[np.arange(len(y)), y] = 1
    return Y

def decode(S, sents, A, A0, temp, wt, obias, tags):
    Z = S * temp
    Z = Z - Z.max(1, keepdims=True)
    Z = Z - np.log(np.exp(Z).sum(1, keepdims=True))
    if 'O' in tags: Z[:, tags.index('O')] += obias
    valid = np.where(A < -1e8, -1e9, A * wt); v0 = np.where(A0 < -1e8, -1e9, A0 * wt)
    out, p = [], 0
    for x in sents:
        out.append([tags[i] for i in viterbi(Z[p:p + len(x)], valid, v0)]); p += len(x)
    return out

def tune(ds, S, dv, tags, A, A0):
    best = None
    sents = [x for x, _ in dv]; gold = [y for _, y in dv]
    key = 'token_accuracy' if ds == 'ud_ewt_pos' else 'entity_f1'
    for temp in (3, 6, 10, 15):
        for wt in (0.3, 0.6, 1.0):
            for ob in ((0,) if ds == 'ud_ewt_pos' else (0, -0.5, -1, -2, -3)):
                m = evaluate(ds, gold, decode(S, sents, A, A0, temp, wt, ob, tags))[key]
                if best is None or m > best[0]: best = (m, temp, wt, ob)
    return best

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        tr, ev = get(ds)
        tags = sorted({t for _, y in tr for t in y})
        order = list(range(len(tr))); random.Random(0).shuffle(order)
        nd = len(tr) // 10
        dv = [tr[i] for i in order[:nd]]; fit = [tr[i] for i in order[nd:]]
        W = ridge(matrix([x for x, _ in fit]), onehot(fit, tags), alpha=2.0)
        A, A0 = transitions(fit, tags)
        best = tune(ds, matrix([x for x, _ in dv]) @ W, dv, tags, A, A0)
        W = ridge(matrix([x for x, _ in tr]), onehot(tr, tags), alpha=2.0)
        A, A0 = transitions(tr, tags)
        pred = decode(matrix([x for x, _ in ev]) @ W, [x for x, _ in ev], A, A0, *best[1:], tags)
        save(2, CAT, ds, 'Ridge (least squares) token scorer on rich sparse lexical/context features + BIO-constrained Viterbi; decoding weights tuned on train-dev',
             'test', len(tr), len(ev), evaluate(ds, [y for _, y in ev], pred), t0)

if __name__ == '__main__':
    main()
