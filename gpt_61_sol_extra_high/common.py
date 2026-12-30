import os, json, time, re, string, hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/path/to/heuristic-nlp/benchmark')
OWN=Path(__file__).resolve().parent
DATASETS={
 'text_classification':['ag_news','imdb','sst2'],
 'sequence_labeling':['conll2003','ud_ewt_pos','wnut17'],
 'sentence_pair':['snli','mrpc','stsb'],
 'extractive_qa':['squad_v1','squad_v2','adversarial_qa'],
 'machine_translation':['multi30k_en_de','iwslt2017_en_de','opus_books_en_fr']}
EVAL={'sst2':'validation','stsb':'validation','squad_v1':'validation','squad_v2':'validation','adversarial_qa':'validation'}
def read_data(category,dataset,split):
 p=ROOT/category/dataset
 if dataset=='opus_books_en_fr':
  ids=set(json.loads((p/'split_indices.json').read_text())[split])
  with (p/'train.jsonl').open() as f:
   rows=[json.loads(line) for i,line in enumerate(f) if i in ids]
 else:
  with (p/(split+'.jsonl')).open() as f: rows=[json.loads(line) for line in f]
 if dataset=='snli': rows=[r for r in rows if r['label']!=-1]
 if dataset=='ud_ewt_pos': rows=[r for r in rows if r['tokens']]
 return rows
def metadata(category,dataset): return json.loads((ROOT/category/dataset/'metadata.json').read_text())
def internal_split(n,frac=.12):
 r=np.random.RandomState(42).permutation(n); k=max(1,int(n*frac))
 return r[k:],r[:k]
def tok(s): return re.findall(r"\w+(?:['’]\w+)?|[^\w\s]",s.lower(),re.UNICODE)
def result(category,dataset,iteration,method,ntrain,neval,metrics,start,extra=None):
 p=OWN/'results'/('iter'+str(iteration))/(category+'__'+dataset+'.json'); p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists(): raise RuntimeError('Refusing to overwrite completed official evaluation '+str(p))
 d=dict(iteration=iteration,category=category,dataset=dataset,method=method,eval_split=EVAL.get(dataset,'test'),num_train=ntrain,num_eval=neval,metrics={k:float(v) for k,v in metrics.items()},elapsed_sec=round(time.time()-start,3))
 if extra:d.update(extra)
 p.write_text(json.dumps(d,indent=2)+'\n'); print(json.dumps(d),flush=True)
def norm_answer(s):
 s=s.lower(); s=''.join(c for c in s if c not in string.punctuation)
 return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def answer_scores(pred,golds):
 from collections import Counter
 p=norm_answer(pred).split(); bestf=beste=0.
 for gold in golds or ['']:
  g=norm_answer(gold).split(); same=sum((Counter(p)&Counter(g)).values())
  f=float(p==g) if not p or not g else 2*same/(len(p)+len(g))
  bestf=max(bestf,f); beste=max(beste,float(p==g))
 return bestf,beste

def qa_metrics(pred,rows):
 z=np.array([answer_scores(p,r['answers']['text']) for p,r in zip(pred,rows)])
 return {'f1':100*z[:,0].mean(),'exact_match':100*z[:,1].mean()}
def pair_fields(r,dataset):
 return (r['premise'],r['hypothesis']) if dataset=='snli' else (r['sentence1'],r['sentence2'])
def mt_fields(r,dataset):
 return (r['en'],r['de']) if dataset=='multi30k_en_de' else (r['translation']['en'],r['translation']['fr' if dataset=='opus_books_en_fr' else 'de'])
def mt_metrics(pred,refs):
 import sacrebleu
 return {'bleu':sacrebleu.corpus_bleu(pred,[refs]).score,'chrf':sacrebleu.corpus_chrf(pred,[refs]).score}
