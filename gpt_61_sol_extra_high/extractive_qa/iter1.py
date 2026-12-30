import sys,time,math,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import Counter,defaultdict
TOKEN=re.compile(r"\w+(?:['’]\w+)?|[^\w\s]",re.UNICODE)
def qkey(q):
 w=[x.lower() for x in TOKEN.findall(q) if x.isalnum()];return ' '.join(w[:2]),w

def atype(words):
 if any(any(c.isdigit() for c in w) for w in words):return 0
 letters=[w for w in words if w[:1].isalpha()]
 if letters and all(w[:1].isupper() for w in letters):return 1
 if any(w[:1].isupper() for w in letters):return 2
 return 3
class SpanModel:
 def fit(self,rows):
  self.df=Counter();seen=set();self.lens=defaultdict(lambda:np.ones(17));self.types=defaultdict(lambda:np.ones(4));self.qcount=Counter();self.n=0
  for r in rows:
   c=r['context']
   if c not in seen:
    seen.add(c);self.n+=1;self.df.update(set(w.lower() for w in TOKEN.findall(c) if w.isalnum()))
   if not r['answers']['text']:continue
   key,q=qkey(r['question']);ans=TOKEN.findall(r['answers']['text'][0]);ln=min(16,len(ans));sh=atype(ans)
   for k in [key,key.split()[0] if key else '', '*']:
    self.lens[k][ln]+=1;self.types[k][sh]+=1;self.qcount[k]+=1
  return self
 def candidates(self,r,limit=64,features=False):
  context=r['context'];matches=list(TOKEN.finditer(context));words=[m.group() for m in matches];low=[w.lower() for w in words];n=len(words)
  if not n:return [('',-100.,[0.]*27)]
  key,q=qkey(r['question']);qset=set(q);weights={w:math.log((self.n+1)/(self.df.get(w,0)+1)) for w in qset};qt=sum(weights.values())+1e-9
  if self.qcount[key]<20:key=key.split()[0] if key else '*'
  if self.qcount[key]<20:key='*'
  lp=np.log(self.lens[key]/self.lens[key].sum());tp=np.log(self.types[key]/self.types[key].sum())
  boundaries=[0]+[i+1 for i,w in enumerate(words) if w in '.?!' and i+1<n]+[n]
  sent=[]
  for a,b in zip(boundaries[:-1],boundaries[1:]):
   ov=sum(weights.get(w,0.) for w in set(low[a:b]))/qt
   sent.append((ov,a,b))
  sent.sort(reverse=True);out=[]
  for rank,(ov,a,b) in enumerate(sent[:3]):
   pos=[i for i in range(a,b) if low[i] in qset and weights.get(low[i],0)>1.5]
   for i in range(a,b):
    if not words[i][:1].isalnum():continue
    for length in range(1,min(12,b-i)+1):
     j=i+length
     if not words[j-1][-1:].isalnum():continue
     ws=words[i:j];typ=atype(ws);qov=sum(weights.get(w,0.) for w in set(low[i:j]))/qt
     dist=min([abs(i-k) for k in pos]+[50]);near=1/(1+dist)
     leftgood=float(i==a or not(words[i][:1].isupper() and words[i-1][:1].isupper()))
     rightgood=float(j==b or not(words[j-1][:1].isupper() and words[j][:1].isupper()))
     score=4*ov+.65*lp[length]+1.1*tp[typ]-2.8*qov+.35*near+.35*(leftgood+rightgood)
     ans=context[matches[i].start():matches[j-1].end()]
     vals=[ov,qov,float(lp[length]),float(tp[typ]),length,near,rank,(i-a)/max(1,b-a),(j-a)/max(1,b-a),i/max(1,n),leftgood,rightgood,float(typ==0),float(typ==1),float(typ==2),float(typ==3),float(words[i][:1].isupper()),float(words[j-1][:1].isupper()),float(i>a and low[i-1] in qset),float(j<b and low[j] in qset),len(q),len(set(low[a:b])&qset),b-a,qt,float(i>a and words[i-1] in ',:('),float(j<b and words[j] in ',.)'),score]
     out.append((ans,score,vals))
  out.sort(key=lambda z:z[1],reverse=True)
  return out[:limit] or [('',-100.,[0.]*27)]
 def predict(self,r,threshold=-1e9):
  c=self.candidates(r,1)[0];return (c[0] if c[1]>=threshold else ''),c[1]

def tune_null(model,dev):
 pred=[model.predict(r) for r in dev];sc=np.array([s for p,s in pred]);thresholds=[-1e9]+list(np.quantile(sc,np.linspace(0,1,21)))+[1e9]
 good=np.array([answer_scores(p,r['answers']['text'])[0] for (p,s),r in zip(pred,dev)]);empty=np.array([not r['answers']['text'] for r in dev],float)
 vals=[float(np.where(sc>=v,good,empty).mean()) for v in thresholds];k=int(np.argmax(vals))
 return float(thresholds[k]),{'null_thresholds':[float(x) for x in thresholds],'f1':[100*v for v in vals],'chosen':float(thresholds[k]),'num_dev':len(dev),'seed':42}
def run(name):
 t=time.time();rows=read_data('extractive_qa',name,'train');threshold=-1e9;validation={}
 if name=='squad_v2':
  a,b=internal_split(len(rows));b=b[:1200];m=SpanModel().fit([rows[i] for i in a]);threshold,validation=tune_null(m,[rows[i] for i in b]);del m
 m=SpanModel().fit(rows);ev=read_data('extractive_qa',name,'validation');p=[m.predict(r,threshold)[0] for r in ev]
 result('extractive_qa',name,1,'Training-derived question-conditioned answer length/type priors and IDF sentence/span retrieval',len(rows),len(ev),qa_metrics(p,ev),t,{'internal_validation':validation})
if __name__=='__main__':run(sys.argv[1])
