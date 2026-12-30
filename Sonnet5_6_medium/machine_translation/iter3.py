import iter2 as m
from iter1 import *
from multiprocessing import Pool

def bleu(h, r): return BLEU().corpus_score(h, [r]).score

def main():
    for ds in (sys.argv[1:] or SETS):
        t0 = time.time()
        S, T, E, refs, split = prepare(ds)
        train = get(ds)[0]
        idx = list(range(len(S))); random.Random(0).shuffle(idx)
        cand = [k for k in idx if 3 <= len(S[k]) <= 60 and T[k]]
        dev = cand[:500]; held = set(dev)
        dS = [S[k] for k in dev]; dR = [train[k][1] for k in dev]
        fS = [s for k, s in enumerate(S) if k not in held]; fT = [t for k, t in enumerate(T) if k not in held]
        A = m.align_both(fS, fT, it1=5, it2=6, stem=5)
        m.M = m.Model(fS, fT, A, E + dS, maxs=7 if ds == 'multi30k_en_de' else 6, order=5)
        del A; gc.collect()
        print('model built', len(m.M.tab), len(m.M.P), round(time.time() - t0), flush=True)
        cfg = dict(beam=20, topn=10, dlim=4)
        w = list(m.WEIGHTS)
        with Pool(NPROC) as p:
            best = bleu(m.translate(p, dS, w, cfg), dR)
            print('dev start', best, flush=True)
            for rnd, factor in enumerate((1.8, 1.35)):
                for d in (7, 5, 8, 0, 1, 2, 3, 4, 6):
                    for new in (w[d] * factor if w[d] else 0.1, w[d] / factor if d not in (4, 5) else w[d] - 0.25 * (factor - 1)):
                        v = w[:d] + [new] + w[d + 1:]
                        s = bleu(m.translate(p, dS, v, cfg), dR)
                        if s > best + 0.02: best, w = s, v; break
                print('round', rnd, best, [round(x, 3) for x in w], flush=True)
            final = dict(beam=60, topn=20, dlim=4)
            for dl in (2, 6):
                s = bleu(m.translate(p, dS, w, dict(cfg, dlim=dl)), dR)
                if s > best + 0.05: best = s; final['dlim'] = dl
            hyps = m.translate(p, E, w, final)
        evaluate(3, ds, hyps, refs, split, len(fS), f'Phrase-based SMT: stem-5 diagonal-prior alignment, longer phrases, 5-gram KN LM, weights tuned by coordinate search on 500 held-out train pairs (dev BLEU {best:.2f}), wider beam (dlim={final["dlim"]})', t0)

if __name__ == '__main__':
    main()
