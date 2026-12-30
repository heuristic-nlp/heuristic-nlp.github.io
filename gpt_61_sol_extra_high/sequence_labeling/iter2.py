import sys,time,gc,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from seqeval.metrics import f1_score
from collections import Counter

def token_features(words,i):
 w=words[i];lo=w.lower();sh=re.sub(r'(.)\1+',r'\1',''.join('X' if c.isupper() else 'x' if c.islower() else 'd' if c.isdigit() else c for c in w))
 d={'bias':1.,'w='+lo:1.,'raw='+w:1.,'shape='+sh:1.,'cap':float(w[:1].isupper()),'allcap':float(w.isupper()),'digit':float(any(c.isdigit() for c in w)),'hyphen':float('-' in w),'length':min(len(w),20)/20}
 for k in range(1,5):d['s'+str(k)+'='+lo[-k:]]=1.;d['p'+str(k)+'='+lo[:k]]=1.
 for off in [-2,-1,1,2]:
  j=i+off;v=words[j].lower() if 0<=j<len(words) else '<BOUND>'
  d[str(off)+'w='+v]=1.
  if 0<=j<len(words):d[str(off)+'cap']=float(words[j][:1].isupper());d[str(off)+'s='+v[-3:]]=1.
  if abs(off)==1:d[str(off)+'pair='+lo+'|'+v]=1.
 return d
class RidgeTagger:
 def __init__(self,alpha=2.):self.alpha=alpha
 def features(self,words,i):return token_features(words,i)
 def fit(self,rows,field,names):
  self.names=names;self.k=len(names);idx={s:i for i,s in enumerate(names)}
  self.vector=DictVectorizer(dtype=np.float64)
  x=self.vector.fit_transform(self.features(r['tokens'],i) for r in rows for i in range(len(r['tokens'])));x=normalize(x,copy=False)
  y=np.array([idx[v] if isinstance(v,str) else v for r in rows for v in r[field]])
  self.coef=np.column_stack([lsqr(x,(y==k).astype(float),damp=np.sqrt(self.alpha),atol=4e-4,btol=4e-4,iter_lim=100)[0] for k in range(self.k)])
  tr=np.ones((self.k,self.k))*.1;st=np.ones(self.k)*.1
  for r in rows:
   yy=[idx[v] if isinstance(v,str) else v for v in r[field]]
   if yy:st[yy[0]]+=1
   for a,b in zip(yy[:-1],yy[1:]):tr[a,b]+=1
  self.tr=np.log(tr/tr.sum(axis=1,keepdims=True));self.st=np.log(st/st.sum());self.invalid=np.zeros_like(tr);self.invalid_start=np.zeros(self.k)
  for j,name in enumerate(names):
   if name.startswith('I-'):
    self.invalid_start[j]=-1e5
    for i,previous in enumerate(names):
     if previous not in ['B-'+name[2:],'I-'+name[2:]]:self.invalid[i,j]=-1e5
  return self
 def emissions(self,rows):
  x=self.vector.transform(self.features(r['tokens'],i) for r in rows for i in range(len(r['tokens'])));z=normalize(x,copy=False)@self.coef
  out=[];a=0
  for r in rows:b=a+len(r['tokens']);out.append(z[a:b]);a=b
  return out
 def decode(self,scores,weight,bias):
  if len(scores)==0:return []
  scores=scores.copy()
  for k,name in enumerate(self.names):
   if name!='O' and (name.startswith('B-') or name.startswith('I-')):scores[:,k]+=bias
  back=[];v=scores[0]+weight*self.st+self.invalid_start
  for em in scores[1:]:
   zz=v[:,None]+weight*self.tr+self.invalid;back.append(zz.argmax(0));v=zz.max(0)+em
  y=[int(v.argmax())]
  for b in reversed(back):y.append(int(b[y[-1]]))
  return [self.names[k] for k in reversed(y)]

def metric(gold,pred,pos):
 return float(np.mean([a==b for g,p in zip(gold,pred) for a,b in zip(g,p)])) if pos else float(f1_score(gold,pred,zero_division=0))
def run(name):
 t=time.time();rows=read_data('sequence_labeling',name,'train');field='upos' if name=='ud_ewt_pos' else 'ner_tags';names=sorted({s for r in rows for s in r[field]}) if field=='upos' else metadata('sequence_labeling',name)['label_schemas'][field]['names'];a,b=internal_split(len(rows));train=[rows[i] for i in a];dev=[rows[i] for i in b]
 m=RidgeTagger().fit(train,field,names);em=m.emissions(dev);gold=[[names[v] if isinstance(v,int) else v for v in r[field]] for r in dev];scores=[]
 for weight in [0.,.02,.06,.12]:
  for bias in ([0.] if field=='upos' else [-.02,0.,.02,.05]):
   p=[m.decode(z,weight,bias) for z in em];scores.append((metric(gold,p,field=='upos'),weight,bias))
 best=max(scores);del m,em;gc.collect();m=RidgeTagger().fit(rows,field,names)
 ev=read_data('sequence_labeling',name,'test');pred=[m.decode(z,best[1],best[2]) for z in m.emissions(ev)];gold=[[names[v] if isinstance(v,int) else v for v in r[field]] for r in ev]
 metrics={'token_accuracy':100*metric(gold,pred,True)}
 if field!='upos':metrics['entity_f1']=100*metric(gold,pred,False)
 result('sequence_labeling',name,2,'Contextual lexical/morphology ridge tag scores with constrained BIO Viterbi decoding',len(rows),len(ev),metrics,t,{'internal_validation':{'grid':[{'score':100*s,'transition':w,'entity_bias':b} for s,w,b in scores],'chosen_transition':best[1],'chosen_entity_bias':best[2],'num_dev':len(dev),'seed':42}})
if __name__=='__main__':run(sys.argv[1])
