"""Iter 1: multinomial Naive Bayes on word uni+bigrams (exact counts)."""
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
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
CAT = 'text_classification'

def main(ds):
    t0 = time.time()
    f, ev = ('sentence', 'validation') if ds == 'sst2' else ('text', 'test')
    tr, te = load(CAT, ds, 'train'), load(CAT, ds, ev)
    v = CountVectorizer(ngram_range=(1, 2), token_pattern=r"\w+|[^\w\s]", binary=True, min_df=2)
    X = v.fit_transform([r[f] for r in tr])
    m = MultinomialNB(alpha=1.0).fit(X, [r['label'] for r in tr])
    p = m.predict(v.transform([r[f] for r in te]))
    acc = 100 * np.mean(p == np.array([r['label'] for r in te]))
    save(1, CAT, ds, 'Multinomial Naive Bayes, binary word uni+bigrams', ev, len(tr), len(te), {'accuracy': acc}, t0)

for d in sys.argv[1:] or ['ag_news', 'imdb', 'sst2']:
    main(d)
