"""Clean-room loading, one-shot evaluation and reporting. Run scripts with dataset name."""
from pathlib import Path
import os,sys,time,json,math,random,hashlib,re,string,collections
from collections import Counter,defaultdict
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
from scipy.stats import pearsonr,spearmanr
W=Path(__file__).resolve().parent
DATA=W.parent/'benchmark'
CATEGORIES=dict(text_classification=['ag_news','imdb','sst2'],sequence_labeling=['conll2003','ud_ewt_pos','wnut17'],sentence_pair=['snli','mrpc','stsb'],extractive_qa=['squad_v1','squad_v2','adversarial_qa'],machine_translation=['multi30k_en_de','iwslt2017_en_de','opus_books_en_fr'])
EXPECTED=[7600,25000,872,3453,2077,1287,9824,1725,1500,10570,11873,3000,1000,8079,6355]
ALL=[(c,d) for c,datasets in CATEGORIES.items() for d in datasets]
SIZES=dict(zip([d for _,d in ALL],EXPECTED))
PRIMARY=dict(zip(SIZES,['accuracy']*3+['entity_f1','token_accuracy','entity_f1','accuracy','accuracy','avg_corr']+['f1']*3+['bleu']*3))
def splitname(c,d):
    return 'validation' if d in ('sst2','stsb') or c=='extractive_qa' else 'test'
def records(c,d,part):
    directory=DATA/c/d
    keep=None
    if d=='opus_books_en_fr':
        ids=json.load(open(directory/'split_indices.json'))[part]
        keep=set(ids)
        assert len(keep)==len(ids)
        part='train'
    rows=[]
    with open(directory/(part+'.jsonl'),'rb') as stream:
        for j,line in enumerate(stream):
            if keep is not None and j not in keep: continue
            r=json.loads(line)
            if d=='snli' and r['label']==-1: continue
            if c=='sequence_labeling' and not r['tokens']: continue
            if c=='machine_translation':
                t=r.get('translation',r)
                r=(t['en'],t['fr' if d=='opus_books_en_fr' else 'de'])
            rows.append(r)
    if keep is not None: assert len(rows)==len(keep)
    return rows
def inputs(c,d,rows):
    if c=='text_classification':return [x['sentence' if d=='sst2' else 'text'] for x in rows]
    if c=='sequence_labeling':return [x['tokens'] for x in rows]
    if c=='sentence_pair':
        a,b=('premise','hypothesis') if d=='snli' else ('sentence1','sentence2')
        return [(x[a],x[b]) for x in rows]
    if c=='extractive_qa':return [(x['question'],x['context']) for x in rows]
    return [x[0] for x in rows]
def labels(c,d,rows):
    if c=='sequence_labeling':
        if d=='ud_ewt_pos':return [x['upos'] for x in rows]
        tags=json.load(open(DATA/c/d/'metadata.json'))['label_schemas']['ner_tags']['names']
        return [[tags[i] for i in x['ner_tags']] for x in rows]
    if c=='extractive_qa':return [x['answers'] for x in rows]
    if c=='machine_translation':return [x[1] for x in rows]
    return [x['label'] for x in rows]
def norm(t):
    v=t.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',v).split())
def qa_item(d,a,p):
    pred=norm(p)
    gold=[norm(t) for t in a['text']]
    if d=='squad_v2':gold=[g for g in gold if g] or ['']
    assert gold
    x=Counter(pred.split())
    def one(g):
        if not pred or not g:return float(pred==g and d=='squad_v2')
        common=sum((x&Counter(g.split())).values())
        return 2*common/(len(pred.split())+len(g.split()))
    return max(map(one,gold)),float(pred in gold)
def metrics(c,d,gold,pred):
    assert len(gold)==len(pred) and len(gold)>0
    if c=='sequence_labeling':
        assert all(len(a)==len(b) for a,b in zip(gold,pred))
        m={'token_accuracy':accuracy_score([v for a in gold for v in a],[v for a in pred for v in a])}
        if d!='ud_ewt_pos':
            from seqeval.metrics import f1_score as seq_f1
            m['entity_f1']=seq_f1(gold,pred)
    elif c=='machine_translation':
        import sacrebleu
        m={'bleu':sacrebleu.corpus_bleu(pred,[gold]).score/100}
        if d=='multi30k_en_de':m['chrf']=sacrebleu.corpus_chrf(pred,[gold]).score/100
    elif c=='extractive_qa':
        f,e=np.mean([qa_item(d,a,p) for a,p in zip(gold,pred)],axis=0)
        m={'f1':f,'em':e}
    elif d=='stsb':
        a=pearsonr(gold,pred)[0]
        b=spearmanr(gold,pred)[0]
        m={'pearson':a,'spearman':b,'avg_corr':(a+b)/2}
    else:
        m={'accuracy':accuracy_score(gold,pred)}
        if d=='mrpc':m['f1']=f1_score(gold,pred)
    return {k:float(v)*100 for k,v in m.items()}
def partition(x,d,limit=2000):
    # fixed groups, never share paragraphs or SNLI premises across inner splits
    key=lambda r:r[1] if d in ('squad_v1','squad_v2','adversarial_qa') else r[0] if d=='snli' else r
    keys=[hashlib.blake2b(str(key(r)).encode(),digest_size=8).digest() for r in x]
    order=list(range(len(x)))
    random.Random(271828).shuffle(order)
    dev=set()
    target=min(limit,max(1,len(x)//10))
    count=Counter(keys)
    total=0
    for i in order:
        if keys[i] not in dev:
            dev.add(keys[i])
            total+=count[keys[i]]
            if total>=target: break
    return [i for i,k in enumerate(keys) if k not in dev],[i for i,k in enumerate(keys) if k in dev]
def take(a,idx):return [a[i] for i in idx]
def report(*a):print(*a,flush=True)
def path(c,d,k):return W/'results'/f'iter{k}'/(c+'__'+d+'.json')
def run(c,k,fit,method):
    d=sys.argv[1]
    assert d in CATEGORIES[c]
    dest=path(c,d,k)
    assert not dest.exists()
    if k>1:assert all(path(a,b,k-1).exists() for a,b in ALL)
    start=time.monotonic()
    rows=records(c,d,'train')
    x=inputs(c,d,rows)
    y=labels(c,d,rows)
    del rows
    report('train',k,d,len(x))
    if k==1:
        i,j=partition(x,d,500 if c=='machine_translation' else 1200)
        fit0=fit(d,take(x,i),take(y,i))
        val=fit0(take(x,j))
        report('train_holdout',len(j),metrics(c,d,take(y,j),val))
        del fit0,val
    predict=fit(d,x,y)
    n=len(x)
    del x,y
    # atomic reservation prevents duplicate scoring even after an interrupted job
    mark=W/'logs'/f'iter{k}_{d}.official'
    mark.touch(exist_ok=False)
    split=splitname(c,d)
    ev=records(c,d,split)
    assert len(ev)==SIZES[d],(len(ev),SIZES[d])
    pred=predict(inputs(c,d,ev))
    m=metrics(c,d,labels(c,d,ev),pred)
    result=dict(iteration=k,category=c,dataset=d,method=method(d),eval_split=split,num_train=n,num_eval=len(ev),metrics=m,elapsed_sec=round(time.monotonic()-start,3))
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    report('complete',d,m,result['elapsed_sec'])
