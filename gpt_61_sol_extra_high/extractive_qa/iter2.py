import sys,time,gc,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import Counter,defaultdict
from sklearn.ensemble import ExtraTreesRegressor
spec=importlib.util.spec_from_file_location('qa_baseline',Path(__file__).with_name('iter1.py'));base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
class LearnedSpanModel(base.SpanModel):
 def fit(self,rows):
  super().fit(rows);self.aw=Counter();self.left=Counter();self.right=Counter();self.qkeys=[k for k,v in self.qcount.most_common(25) if k!='*'];self.qidx={k:i for i,k in enumerate(self.qkeys)}
  for r in rows:
   if not r['answers']['text']:continue
   ans=r['answers']['text'][0];self.aw.update(w.lower() for w in base.TOKEN.findall(ans));start=r['answers']['answer_start'][0];end=start+len(ans);left=base.TOKEN.findall(r['context'][:start]);right=base.TOKEN.findall(r['context'][end:]);self.left[left[-1].lower() if left else '<s>']+=1;self.right[right[0].lower() if right else '</s>']+=1
  rng=np.random.RandomState(51);indices=rng.choice(len(rows),min(6500,len(rows)),replace=False);xx=[];yy=[];oracles=[]
  for number,idx in enumerate(indices):
   r=rows[int(idx)];cs=self.candidates(r,160);targets=np.array([answer_scores(c[0],r['answers']['text'])[0] for c in cs]);oracles.append(float(targets.max()))
   chosen=set(range(min(8,len(cs))))|set(np.argsort(targets)[-4:].tolist())|set(rng.choice(len(cs),min(8,len(cs)),replace=False).tolist())
   for j in chosen:xx.append(cs[j][2]);yy.append(targets[j])
  self.train_oracle=float(np.mean(oracles));self.tree=ExtraTreesRegressor(n_estimators=100,max_depth=20,min_samples_leaf=6,max_features=.85,n_jobs=3,random_state=42).fit(np.asarray(xx,dtype=np.float32),np.asarray(yy,dtype=np.float32))
  return self
 def candidates(self,r,limit=64,features=False):
  cs=super().candidates(r,limit);key,q=base.qkey(r['question']);qbits=[float(key==k) for k in self.qkeys]
  out=[]
  for ans,score,vals in cs:
   words=base.TOKEN.findall(ans);logs=[np.log1p(self.aw.get(w.lower(),0))-np.log1p(self.df.get(w.lower(),0)) for w in words];start=r['context'].find(ans);end=start+len(ans);l=base.TOKEN.findall(r['context'][max(0,start-45):start]);rr=base.TOKEN.findall(r['context'][end:end+45]);lw=l[-1].lower() if l else '<s>';rw=rr[0].lower() if rr else '</s>'
   more=[float(np.mean(logs)) if logs else -10.,max(logs) if logs else -10.,float(np.log1p(self.left.get(lw,0))),float(np.log1p(self.right.get(rw,0))),len(ans),sum(not w.isalnum() for w in words),float(lw in set(q)),float(rw in set(q))]
   out.append((ans,score,vals+more+qbits))
  return out
 def predict(self,r,threshold=-1e9,blend=0.):
  cs=self.candidates(r,64);scores=self.tree.predict(np.array([c[2] for c in cs],dtype=np.float32));prior=np.array([c[1] for c in cs]);prior=(prior-prior.max())/max(1.,prior.std());scores=scores+blend*prior;k=int(scores.argmax());return (cs[k][0] if scores[k]>=threshold else ''),float(scores[k])

def validate(m,dev,null):
 all_cs=[m.candidates(r,64) for r in dev];all_scores=[m.tree.predict(np.asarray([c[2] for c in cs],dtype=np.float32)) for cs in all_cs];configs=[]
 for blend in [0.,.03,.08]:
  ans=[];conf=[]
  for cs,sc in zip(all_cs,all_scores):
   prior=np.array([c[1] for c in cs]);z=sc+blend*(prior-prior.max())/max(1.,prior.std());k=int(z.argmax());ans.append(cs[k][0]);conf.append(float(z[k]))
  conf=np.array(conf);f=np.array([answer_scores(p,r['answers']['text'])[0] for p,r in zip(ans,dev)]);empty=np.array([not r['answers']['text'] for r in dev],float)
  th=[-1e9]+list(np.quantile(conf,np.linspace(0,1,21)))+[1e9] if null else [-1e9]
  for threshold in th:configs.append((float(np.where(conf>=threshold,f,empty).mean()),blend,float(threshold)))
 best=max(configs);return best,{'grid':[{'f1':100*a,'blend':b,'null_threshold':c} for a,b,c in configs],'num_dev':len(dev),'seed':42,'train_candidate_oracle_f1':100*m.train_oracle}
def run(name):
 t=time.time();rows=read_data('extractive_qa',name,'train');a,b=internal_split(len(rows));dev=[rows[i] for i in b[:650]];m=LearnedSpanModel().fit([rows[i] for i in a]);best,validation=validate(m,dev,name=='squad_v2');del m;gc.collect();m=LearnedSpanModel().fit(rows)
 ev=read_data('extractive_qa',name,'validation');pred=[m.predict(r,best[2],best[1])[0] for r in ev]
 result('extractive_qa',name,2,'Extra-trees span F1 regression over lexical retrieval candidates, question priors and learned boundary statistics',len(rows),len(ev),qa_metrics(pred,ev),t,{'internal_validation':validation,'chosen_blend':best[1],'chosen_null_threshold':best[2]})
if __name__=='__main__':run(sys.argv[1])
