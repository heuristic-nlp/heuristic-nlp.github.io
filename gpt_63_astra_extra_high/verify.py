"""Integrity checks on aggregate output only. Never loads evaluation data."""
from bench import *
import importlib.metadata
def verify():
    train=dict(zip(SIZES,[120000,25000,67349,14041,12544,3394,549367,3668,5749,87599,130319,30000,29000,205977,114376]))
    extra={'conll2003':['token_accuracy'],'wnut17':['token_accuracy'],'stsb':['pearson','spearman'],'mrpc':['f1'],'squad_v1':['em'],'squad_v2':['em'],'adversarial_qa':['em'],'multi30k_en_de':['chrf']}
    ids=json.load(open(DATA/'machine_translation/opus_books_en_fr/split_indices.json'))
    assert not set(ids['train']).intersection(ids['test'])
    assert len(set(ids['train']))==train['opus_books_en_fr']
    assert len(set(ids['test']))==SIZES['opus_books_en_fr']
    rows=[]
    for k in range(1,4):
        assert len(tuple((W/'results'/f'iter{k}').glob('*.json')))==15
        for c,d in ALL:
            source=W/c/f'iter{k}.py'
            assert source.is_file()
            assert (W/'logs'/f'iter{k}_{d}.official').is_file()
            log=(W/'logs'/f'iter{k}_{d}.log').read_text().splitlines()
            assert sum(r.startswith('complete '+d+' ') for r in log)==1
            o=json.loads(path(c,d,k).read_text())
            assert o['num_train']==train[d],(d,o['num_train'])
            assert o['num_eval']==SIZES[d] and o['eval_split']==splitname(c,d)
            assert o['iteration']==k and o['category']==c and o['dataset']==d
            m=o['metrics']
            for key in [PRIMARY[d]]+extra.get(d,[]):assert key in m and 0<=m[key]<=100
            if d=='stsb':assert abs((m['pearson']+m['spearman'])/2-m['avg_corr'])<1e-9
            rows.append(m[PRIMARY[d]])
    a=np.array(rows).reshape(3,15)
    main=json.load(open(W/'results/summary.json'))
    check=np.vstack([a,a.max(0)]).T
    for i,(c,d) in enumerate(ALL):
        obj=main['benchmarks'][i]
        assert obj['dataset']==d and obj['metric']==PRIMARY[d]
        assert np.allclose([obj[key] for key in ['iter1','iter2','iter3','best_hl']],check[i],atol=1e-10,rtol=0)
    means=check.mean(0)
    assert np.allclose(means,[main['macro_average'][key] for key in ['iter1','iter2','iter3','best_hl']],atol=1e-10,rtol=0)
    print('Verified',len(rows),'official results. Primary macro averages',means.tolist())
    print('Winners',np.bincount(a.argmax(0)+1,minlength=4)[1:].tolist())
    print('Versions',{m:importlib.metadata.version(m) for m in ('numpy','scipy','scikit-learn','sacrebleu','seqeval')})
if __name__=='__main__':verify()
