import json, glob
ME = '/path/to/heuristic-nlp/Sonnet5_6_medium'
order = [('text_classification', d, 'accuracy') for d in ('ag_news', 'imdb', 'sst2')]
order += [('sequence_labeling', 'conll2003', 'entity_f1'), ('sequence_labeling', 'ud_ewt_pos', 'token_accuracy'), ('sequence_labeling', 'wnut17', 'entity_f1')]
order += [('sentence_pair', 'snli', 'accuracy'), ('sentence_pair', 'mrpc', 'accuracy'), ('sentence_pair', 'stsb', 'avg_corr')]
order += [('extractive_qa', d, 'f1') for d in ('squad_v1', 'squad_v2', 'adversarial_qa')]
order += [('machine_translation', d, 'bleu') for d in ('multi30k_en_de', 'iwslt2017_en_de', 'opus_books_en_fr')]
rows = []
for cat, ds, m in order:
    v = [json.load(open(f'{ME}/results/iter{k}/{cat}__{ds}.json'))['metrics'][m] for k in (1, 2, 3)]
    rows.append(dict(category=cat, dataset=ds, metric=m, iter1=v[0], iter2=v[1], iter3=v[2], best=max(v)))
macro = {k: round(sum(r[k] for r in rows) / 15, 5) for k in ('iter1', 'iter2', 'iter3', 'best')}
json.dump(dict(benchmarks=rows, macro_average=macro, num_runs=45, note='best = per-dataset maximum over iterations, selected on eval scores'), open(f'{ME}/results/summary.json', 'w'), indent=2)
for r in rows: print(f"| {r['dataset']} | {r['metric']} | {r['iter1']:.2f} | {r['iter2']:.2f} | {r['iter3']:.2f} | {r['best']:.2f} |")
print(macro)
