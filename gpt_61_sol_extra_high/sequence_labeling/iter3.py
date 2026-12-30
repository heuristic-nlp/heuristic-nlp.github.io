import sys,time,gc,hashlib,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import Counter
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.naive_bayes import ComplementNB
spec=importlib.util.spec_from_file_location('seq_second',Path(__file__).with_name('iter2.py'));base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def entity_split(rows,field,names):
 if field=='upos':return internal_split(len(rows))
 a=[];b=[];rng=np.random.RandomState(42)
 for i,r in enumerate(rows):
  tags=[names[v] for v in r[field]];phrases=[];current=[];typ=''
  for w,t in list(zip(r['tokens'],tags))+[('', 'O')]:
   if current and (not t.startswith('I-') or t[2:]!=typ):phrases.append(' '.join(current).lower());current=[]
   if t.startswith('B-') or t.startswith('I-'):current.append(w);typ=t[2:]
  held=any(int(hashlib.sha1(s.encode()).hexdigest()[:8],16)%8==0 for s in phrases)
  if held or (not phrases and rng.rand()<.12):b.append(i)
  else:a.append(i)
 b=np.array(b);b=rng.permutation(b)[:1500]
 return np.array(a),b
class BalancedTagger(base.RidgeTagger):
 def features(self,words,i):
  d=base.token_features(words,i);w=words[i].lower()
  for key in list(d):
   if key.startswith(('w=','raw=')) and self.wfreq[w]<3:d[key]*=.35
  for k in [5,6]:d['s'+str(k)+'='+w[-k:]]=1.
  for off in [-1,1]:
   j=i+off
   if 0<=j<len(words):
    p=words[j];d[str(off)+'shape='+''.join('X' if c.isupper() else 'x' if c.islower() else 'd' if c.isdigit() else c for c in p)[:14]]=1.
  if i>0 and i+1<len(words):d['around='+words[i-1].lower()+'|'+words[i+1].lower()]=1.
  return d
 def fit(self,rows,field,names):
  self.names=names;self.k=len(names);idx={s:i for i,s in enumerate(names)};self.wfreq=Counter(w.lower() for r in rows for w in r['tokens']);self.vector=DictVectorizer(dtype=np.float64)
  raw=self.vector.fit_transform(self.features(r['tokens'],i) for r in rows for i in range(len(r['tokens'])));y=np.array([idx[v] if isinstance(v,str) else v for r in rows for v in r[field]]);freq=np.bincount(y,minlength=self.k).astype(float)+1
  rw=np.minimum(10.,np.sqrt(freq.max()/freq[y])) if field!='upos' else np.ones(len(y));root=np.sqrt(rw);x=normalize(raw,copy=True).multiply(root[:,None]).tocsr()
  self.coef=np.column_stack([lsqr(x,(y==k).astype(float)*root,damp=np.sqrt(2.),atol=3e-4,btol=3e-4,iter_lim=110)[0] for k in range(self.k)]);self.nb=ComplementNB(alpha=.5).fit(raw,y)
  tr=np.ones((self.k,self.k))*.2;st=np.ones(self.k)*.2
  for r in rows:
   yy=[idx[v] if isinstance(v,str) else v for v in r[field]]
   if yy:st[yy[0]]+=1
   for a,b in zip(yy[:-1],yy[1:]):tr[a,b]+=1
  self.tr=np.log(tr/tr.sum(1,keepdims=True));self.st=np.log(st/st.sum());self.invalid=np.zeros_like(tr);self.invalid_start=np.zeros(self.k)
  for j,name in enumerate(names):
   if name.startswith('I-'):
    self.invalid_start[j]=-1e5
    for i,previous in enumerate(names):
     if previous not in ['B-'+name[2:],'I-'+name[2:]]:self.invalid[i,j]=-1e5
  return self
 def views(self,rows):
  x=self.vector.transform(self.features(r['tokens'],i) for r in rows for i in range(len(r['tokens'])));r=normalize(x,copy=True)@self.coef;r=np.maximum(r,1e-6);r/=r.sum(1,keepdims=True);nb=softmax(self.nb.predict_log_proba(x)/3.,axis=1);n=np.zeros_like(r);n[:,self.nb.classes_.astype(int)]=nb
  out=[];a=0
  for row in rows:b=a+len(row['tokens']);out.append((r[a:b],n[a:b]));a=b
  return out

def run(name):
 t=time.time();rows=read_data('sequence_labeling',name,'train');field='upos' if name=='ud_ewt_pos' else 'ner_tags';names=sorted({s for r in rows for s in r[field]}) if field=='upos' else metadata('sequence_labeling',name)['label_schemas'][field]['names'];a,b=entity_split(rows,field,names);tr=[rows[i] for i in a];dev=[rows[i] for i in b];m=BalancedTagger().fit(tr,field,names);views=m.views(dev);gold=[[names[v] if isinstance(v,int) else v for v in r[field]] for r in dev];grid=[]
 for mix in [0.,.25,.5,.75,1.]:
  for weight in [0.,.02,.06]:
   for bias in ([0.] if field=='upos' else [0.,.1,.2,.35]):
    pred=[m.decode((1-mix)*r+mix*n,weight,bias) for r,n in views];grid.append((base.metric(gold,pred,field=='upos'),mix,weight,bias))
 best=max(grid);del m,views;gc.collect();m=BalancedTagger().fit(rows,field,names)
 ev=read_data('sequence_labeling',name,'test');pred=[m.decode((1-best[1])*r+best[1]*n,best[2],best[3]) for r,n in m.views(ev)];gold=[[names[v] if isinstance(v,int) else v for v in r[field]] for r in ev];metrics={'token_accuracy':100*base.metric(gold,pred,True)}
 if field!='upos':metrics['entity_f1']=100*base.metric(gold,pred,False)
 result('sequence_labeling',name,3,'Class-balanced contextual ridge and complement-count NB ensemble with entity-name-group internal validation and BIO Viterbi',len(rows),len(ev),metrics,t,{'internal_validation':{'grid':[{'score':100*s,'nb_weight':m,'transition':w,'entity_bias':b} for s,m,w,b in grid],'chosen':{'nb_weight':best[1],'transition':best[2],'entity_bias':best[3]},'num_train':len(a),'num_dev':len(b),'holdout':'entity-name hash groups' if field!='upos' else 'random training rows','seed':42}})
if __name__=='__main__':run(sys.argv[1])
