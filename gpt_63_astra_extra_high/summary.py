from bench import *
def summarize():
    rows=[]
    for c,d in ALL:
        vals=[]
        for k in range(1,4):
            r=json.loads(path(c,d,k).read_text())
            assert (r['category'],r['dataset'],r['iteration'])==(c,d,k)
            assert r['num_eval']==SIZES[d] and r['eval_split']==splitname(c,d)
            assert r['num_train']>0 and r['elapsed_sec']>0 and r['method']
            assert all(math.isfinite(v) for v in r['metrics'].values())
            if k==1:n=r['num_train']
            assert n==r['num_train']
            vals.append(r['metrics'][PRIMARY[d]])
        rows.append(dict(category=c,dataset=d,metric=PRIMARY[d],iter1=vals[0],iter2=vals[1],iter3=vals[2],best_hl=max(vals)))
    cols=['iter1','iter2','iter3','best_hl']
    macro={k:math.fsum(r[k] for r in rows)/len(rows) for k in cols}
    table=['| Dataset | Metric | Iter 1 | Iter 2 | Iter 3 | Best HL |','|:--|:--|--:|--:|--:|--:|']
    for r in rows+[dict(dataset='15-benchmark Macro Average',metric='',**macro)]:
        table.append('| '+r['dataset']+' | '+r['metric']+' | '+' | '.join(format(r[k],'.2f') for k in cols)+' |')
    obj=dict(benchmarks=rows,macro_average=macro,scale='0-100',best_hl_rule='Per-dataset maximum of the three primary scores. Macro is the mean of the 15 maxima.')
    (W/'results/summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print('\n'.join(table))
if __name__=='__main__':summarize()
