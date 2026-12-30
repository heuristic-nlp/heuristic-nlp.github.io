import sys,time,gc,math,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import Counter,defaultdict
from sklearn.ensemble import ExtraTreesRegressor
spec=importlib.util.spec_from_file_location('qa_first',Path(__file__).with_name('iter1.py'));base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
class BroadSpanModel(base.SpanModel):
 def fit(self,rows):
  super().fit(rows);self.aw=Counter();self.left=Counter();self.right=Counter();self.beforeq=defaultdict(Counter);self.afterq=defaultdict(Counter);self.qtotal=Counter();self.qkeys=[k for k,n in self.qcount.most_common(24) if k!='*']
  for r in rows:
   if not r['answers']['text']:continue
   ans=r['answers']['text'][0];start=r['answers']['answer_start'][0];end=start+len(ans);self.aw.update(w.lower() for w in base.TOKEN.findall(ans));ll=base.TOKEN.findall(r['context'][max(0,start-50):start]);rr=base.TOKEN.findall(r['context'][end:end+50]);lw=ll[-1].lower() if ll else '<s>';rw=rr[0].lower() if rr else '</s>';self.left[lw]+=1;self.right[rw]+=1;key,q=base.qkey(r['question'])
   for w in set(q):self.beforeq[w][lw]+=1;self.afterq[w][rw]+=1;self.qtotal[w]+=1
  self.boundary_total=sum(self.left.values());rng=np.random.RandomState(71);idx=rng.choice(len(rows),min(8500,len(rows)),False);xx=[];yy=[];oracle=[]
  for i in idx:
   r=rows[int(i)];ans,prior,x=self.candidates(r,512);target=np.array([answer_scores(s,r['answers']['text'])[0] for s in ans]);oracle.append(float(target.max()));take=set(range(min(8,len(ans))))|set(np.argsort(target)[-6:].tolist())|set(rng.choice(len(ans),min(10,len(ans)),False).tolist())
   for j in take:xx.append(x[j]);yy.append(target[j])
  self.oracle=float(np.mean(oracle));self.tree=ExtraTreesRegressor(n_estimators=150,max_depth=24,min_samples_leaf=5,max_features=.9,n_jobs=3,random_state=71).fit(np.asarray(xx,np.float32),np.asarray(yy,np.float32));return self
 def compatibility(self,q,words,left=True):
  table=self.beforeq if left else self.afterq;bg=self.left if left else self.right;out=np.zeros(len(words))
  for i,word in enumerate(words):
   prob=(bg.get(word,0)+1)/(self.boundary_total+len(bg));val=0.;den=0.
   for qw in set(q):
    weight=max(0.,math.log((self.n+1)/(self.df.get(qw,0)+1)));count=table.get(qw,{}).get(word,0);total=self.qtotal.get(qw,0)
    if count and total:val+=weight*count/(count+5)*np.clip(math.log((count+5*prob)/(total+5)/prob),-3,3)
    den+=weight
   out[i]=val/max(1.,den)
  return out
 def candidates(self,r,limit=384):
  context=r['context'];ms=list(base.TOKEN.finditer(context));words=[m.group() for m in ms];low=[w.lower() for w in words];n=len(words)
  if not n:return [''],np.array([-100.]),np.zeros((1,42+len(self.qkeys)),np.float32)
  key,q=base.qkey(r['question']);qset=set(q);weights={w:math.log((self.n+1)/(self.df.get(w,0)+1)) for w in qset};qt=sum(weights.values())+1e-9;fullkey=key
  if self.qcount[key]<20:key=key.split()[0] if key else '*'
  if self.qcount[key]<20:key='*'
  lp=np.log(self.lens[key]/self.lens[key].sum());tp=np.log(self.types[key]/self.types[key].sum());cap=np.array([w[:1].isupper() for w in words]);letter=np.array([w[:1].isalpha() for w in words]);digit=np.array([any(c.isdigit() for c in w) for w in words]);alnum=np.array([w[:1].isalnum() for w in words]);lastalnum=np.array([w[-1:].isalnum() for w in words]);punct=np.array([not w.isalnum() for w in words]);qw=np.array([weights.get(w,0.) for w in low]);idf=np.array([math.log((self.n+1)/(self.df.get(w,0)+1)) for w in low]);anslog=np.array([math.log1p(self.aw.get(w,0))-math.log(self.df.get(w,0)+100) for w in low]);prefix=lambda z:np.r_[0.,np.cumsum(z)]
  pc=prefix(cap&letter);pl=prefix(letter);pd=prefix(digit);pp=prefix(punct);pq=prefix(qw);pi=prefix(idf);pa=prefix(anslog);prev=['<s>']+low[:-1];after=low[1:]+['</s>'];lc=np.log1p([self.left.get(w,0) for w in prev]);rc=np.log1p([self.right.get(w,0) for w in after]);lcompat=self.compatibility(q,prev,True);rcompat=self.compatibility(q,after,False)
  boundaries=[0]+[i+1 for i,w in enumerate(words) if w in '.?!' and i+1<n]+[n];sent=[]
  for a,b in zip(boundaries[:-1],boundaries[1:]):sent.append((sum(weights.get(w,0) for w in set(low[a:b]))/qt,a,b))
  sent.sort(reverse=True);blocks=[];starts=[];ends=[];priors=[]
  for rank,(ov,a,b) in enumerate(sent[:4]):
   ii=np.repeat(np.arange(a,b),24);length=np.tile(np.arange(1,25),b-a);jj=ii+length;ok=jj<=b;ii=ii[ok];jj=jj[ok];length=length[ok];ok=alnum[ii]&lastalnum[jj-1];ii=ii[ok];jj=jj[ok];length=length[ok]
   if not len(ii):continue
   digitcount=pd[jj]-pd[ii];capcount=pc[jj]-pc[ii];lettercount=pl[jj]-pl[ii];typ=np.where(digitcount>0,0,np.where((lettercount>0)&(capcount==lettercount),1,np.where(capcount>0,2,3))).astype(int);qov=(pq[jj]-pq[ii])/qt;anchors=np.array([i for i in range(a,b) if qw[i]>1.5]);dist=np.min(np.abs(ii[:,None]-anchors[None,:]),axis=1) if len(anchors) else np.ones(len(ii))*50;near=1/(1+dist);leftgood=~(cap[ii]&np.r_[False,cap[:-1]][ii]);rightgood=~(cap[jj-1]&np.r_[cap[1:],False][jj-1]);lprob=lp[np.minimum(length,16)]-.04*np.maximum(0,length-16);tprob=tp[typ]
   prior=4*ov+.65*lprob+1.1*tprob-2.8*qov+.35*near+.35*(leftgood.astype(float)+rightgood.astype(float))
   # Exactly 42 numeric features, followed by training-derived question-prefix indicators.
   vals=[np.full(len(ii),ov),qov,lprob,tprob,length,near,np.full(len(ii),rank),(ii-a)/max(1,b-a),(jj-a)/max(1,b-a),ii/max(1,n),leftgood,rightgood,typ==0,typ==1,typ==2,typ==3,cap[ii],cap[jj-1],np.array([prev[i] in qset for i in ii]),np.array([after[j-1] in qset for j in jj]),np.full(len(ii),len(q)),np.full(len(ii),len(set(low[a:b])&qset)),np.full(len(ii),b-a),np.full(len(ii),qt),np.array([prev[i] in ',:(' for i in ii]),np.array([after[j-1] in ',.)' for j in jj]),prior,(pa[jj]-pa[ii])/length,(pi[jj]-pi[ii])/length,lc[ii],rc[jj-1],lcompat[ii],rcompat[jj-1],capcount/length,digitcount/length,(pp[jj]-pp[ii])/length,lettercount/length,(jj-ii)/max(1,b-a),np.array([len(words[i]) for i in ii]),np.array([len(words[j-1]) for j in jj]),lcompat[ii]+rcompat[jj-1],np.abs(lcompat[ii]-rcompat[jj-1])]
   x=np.column_stack(vals+[np.full(len(ii),float(fullkey==k)) for k in self.qkeys]).astype(np.float32);blocks.append(x);starts.extend(ii.tolist());ends.extend(jj.tolist());priors.extend(prior.tolist())
  if not blocks:return [''],np.array([-100.]),np.zeros((1,42+len(self.qkeys)),np.float32)
  x=np.vstack(blocks);prior=np.array(priors);take=np.argsort(prior)[::-1][:limit];ans=[context[ms[starts[k]].start():ms[ends[k]-1].end()] for k in take];return ans,prior[take],x[take]
 def raw_predictions(self,rows,limit=384):
  out=[]
  for a in range(0,len(rows),48):
   cs=[self.candidates(r,limit) for r in rows[a:a+48]];scores=self.tree.predict(np.vstack([c[2] for c in cs]));at=0
   for ans,prior,x in cs:out.append((ans,prior,scores[at:at+len(ans)]));at+=len(ans)
  return out

def select(raw,rows,null):
 configs=[]
 for blend in [0.,.02,.06]:
  confidence=[];answer=[]
  for ans,prior,score in raw:
   z=score+blend*(prior-prior.max())/max(1.,prior.std());k=int(z.argmax());confidence.append(float(z[k]));answer.append(ans[k])
  c=np.array(confidence);good=np.array([answer_scores(p,r['answers']['text'])[0] for p,r in zip(answer,rows)]);empty=np.array([not r['answers']['text'] for r in rows],float);thresholds=[-1e9]+list(np.quantile(c,np.linspace(0,1,21)))+[1e9] if null else [-1e9]
  for threshold in thresholds:configs.append((float(np.where(c>=threshold,good,empty).mean()),blend,float(threshold)))
 return max(configs),configs
def predict(raw,best):
 out=[]
 for ans,prior,score in raw:
  z=score+best[1]*(prior-prior.max())/max(1.,prior.std());k=int(z.argmax());out.append(ans[k] if z[k]>=best[2] else '')
 return out
def run(name):
 t=time.time();rows=read_data('extractive_qa',name,'train');a,b=internal_split(len(rows));dev_indices=b[:850]
 if name=='squad_v2':
  answerable=[i for i in b if rows[i]['answers']['text']];empty=[i for i in b if not rows[i]['answers']['text']];nn=min(425,len(answerable),len(empty));dev_indices=np.random.RandomState(42).permutation(answerable[:nn]+empty[:nn])
 dev=[rows[i] for i in dev_indices];m=BroadSpanModel().fit([rows[i] for i in a]);raw=m.raw_predictions(dev);best,grid=select(raw,dev,name=='squad_v2');validation={'grid':[{'f1':100*s,'prior_blend':p,'null_threshold':th} for s,p,th in grid],'chosen_prior_blend':best[1],'chosen_null_threshold':best[2],'num_dev':len(dev),'validation_balance':'equal answerable and unanswerable training rows' if name=='squad_v2' else 'natural training distribution','train_candidate_oracle_f1':100*m.oracle,'max_span_tokens':24,'inference_candidates':384,'seed':42};del m,raw;gc.collect();m=BroadSpanModel().fit(rows)
 ev=read_data('extractive_qa',name,'validation');pred=predict(m.raw_predictions(ev),best)
 result('extractive_qa',name,3,'Broad vectorized 24-token span search with learned question-boundary association and batched extra-trees F1 ranking',len(rows),len(ev),qa_metrics(pred,ev),t,{'internal_validation':validation})
if __name__=='__main__':run(sys.argv[1])
