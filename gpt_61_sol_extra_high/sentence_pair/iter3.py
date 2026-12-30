import sys,time,gc,importlib.util,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from linear_algebra import CountRatioRidge
from collections import Counter,defaultdict
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score
from scipy.special import softmax
from scipy.stats import pearsonr,spearmanr
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import linear_sum_assignment
spec=importlib.util.spec_from_file_location('pair_second',Path(__file__).with_name('iter2.py'));base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def nli_features(r):
 a=tok(r['premise']);b=tok(r['hypothesis']);sa=set(a);sb=set(b);out=base.nli_features(r).split()
 out+=['h3='+'~'.join(b[i:i+3]) for i in range(len(b)-2)]+['pgap='+a[i]+'~'+a[i+2] for i in range(len(a)-2)]+['hgap='+b[i]+'~'+b[i+2] for i in range(len(b)-2)]
 for w in b:
  best=max((len(__import__('os').path.commonprefix([w,v]))/max(1,len(w),len(v)) for v in a),default=0)
  out.append('spell='+w+'~'+str(int(best*5)))
 return ' '.join(out)
class SemanticFeatures(base.PairFeatures):
 def fit(self,rows,name):
  super().fit(rows,name);self.assoc=defaultdict(Counter)
  for r in rows:
   if (name=='stsb' and r['label']<4.) or (name=='mrpc' and r['label']!=1):continue
   a,b=pair_fields(r,name);aa=tok(a);bb=tok(b);sa=set(aa);sb=set(bb);ua=[w for w in aa if w not in sb and w.isalnum()];ub=[w for w in bb if w not in sa and w.isalnum()]
   for u in ua:
    for v in ub:self.assoc[u][v]+=1.;self.assoc[v][u]+=1.
  self.lex={u:{v:c/max(1.,max(cc.values())) for v,c in cc.items() if c>=2} for u,cc in self.assoc.items()};self.assoc=None
  return self
 def transform(self,rows,name):
  x=super().transform(rows,name);extra=[]
  for r in rows:
   a,b=pair_fields(r,name);aa=tok(a);bb=tok(b);sim=np.zeros((len(aa),len(bb)));learn=np.zeros_like(sim)
   for i,u in enumerate(aa):
    gu={u[k:k+3] for k in range(max(1,len(u)-2))}
    for j,v in enumerate(bb):
     if u==v:sim[i,j]=1.;learn[i,j]=1.;continue
     gv={v[k:k+3] for k in range(max(1,len(v)-2))};string=len(gu&gv)/max(1,len(gu|gv));p=self.lex.get(u,{}).get(v,0.);learn[i,j]=p;sim[i,j]=max(.6*string,.8*p)
   if sim.size:
    ii,jj=linear_sum_assignment(-sim);vals=[sim[ii,jj].sum()/max(1,len(aa),len(bb)),sim.max(1).mean(),sim.max(0).mean(),learn.max(1).mean(),learn.max(0).mean(),float((sim.max(1)>.7).mean()),float((sim.max(0)>.7).mean())]
   else:vals=[0.]*7
   extra.append(vals)
  return np.hstack([x,np.asarray(extra)])
def kernel_fit(x,y,gamma,alpha):
 k=np.exp(-gamma*cdist(x,x,'sqeuclidean'));k.flat[::len(k)+1]+=alpha;return cho_solve(cho_factor(k,overwrite_a=True,check_finite=False),y,check_finite=False)
def kernel_pred(z,x,coef,gamma):return np.exp(-gamma*cdist(z,x,'sqeuclidean'))@coef

def run(name):
 t=time.time();rows=read_data('sentence_pair',name,'train');y=np.array([r['label'] for r in rows]);a,b=internal_split(len(rows),.15 if name=='snli' else .2)
 if name=='snli':
  texts=[nli_features(r) for r in rows];params=dict(token_pattern=r'\S+',min_df=3,max_features=450000,binary=True,dtype=np.float64);v=CountVectorizer(**params);x=v.fit_transform(texts[i] for i in a);z=v.transform(texts[i] for i in b);nb=ComplementNB(alpha=.5).fit(x,y[a]);npb=softmax(nb.predict_log_proba(z)/2.,axis=1);configs=[]
  for alpha in [.5,3.]:
   m=CountRatioRidge().fit(x,y[a],alpha);rp=softmax(m.decision_function(z)*2.,axis=1)
   for weight in [0.,.15,.3,.5,1.]:configs.append((float(accuracy_score(y[b],m.classes[((1-weight)*rp+weight*npb).argmax(1)])),alpha,weight))
  best=max(configs);del x,z,m,nb;gc.collect();v=CountVectorizer(**params);x=v.fit_transform(texts);m=CountRatioRidge().fit(x,y,best[1]);nb=ComplementNB(alpha=.5).fit(x,y);del x;gc.collect()
  ev=read_data('sentence_pair',name,'test');z=v.transform(nli_features(r) for r in ev);pr=(1-best[2])*softmax(m.decision_function(z)*2.,axis=1)+best[2]*softmax(nb.predict_log_proba(z)/2.,axis=1);p=m.classes[pr.argmax(1)];met={'accuracy':100*accuracy_score([r['label'] for r in ev],p)};validation={'grid':[{'accuracy':100*s,'ridge_alpha':al,'nb_weight':w} for s,al,w in configs],'chosen_alpha':best[1],'chosen_nb_weight':best[2],'num_dev':len(b),'seed':42}
 else:
  tr=[rows[i] for i in a];dv=[rows[i] for i in b];f=SemanticFeatures().fit(tr,name);raw=f.transform(tr,name);zd=f.transform(dv,name);scaler=StandardScaler().fit(raw);x=np.clip(scaler.transform(raw),-8,8);z=np.clip(scaler.transform(zd),-8,8);trees=[]
  for leaf in [4,12]:
   tree=ExtraTreesRegressor(n_estimators=220,max_depth=22,min_samples_leaf=leaf,max_features=1.,n_jobs=3,random_state=42).fit(raw,y[a]);trees.append(tree.predict(zd))
  configs=[]
  for gamma in [.03,.1]:
   for alpha in [1.,10.]:
    coef=kernel_fit(x,y[a],gamma,alpha);kp=kernel_pred(z,x,coef,gamma)
    for leaf,tp in zip([4,12],trees):
     for weight in [0.,.5,1.]:
      pred=weight*kp+(1-weight)*tp
      for threshold in ([.4,.5,.6] if name=='mrpc' else [0.]):
       score=float(accuracy_score(y[b],pred>=threshold)) if name=='mrpc' else float((pearsonr(y[b],pred).statistic+spearmanr(y[b],pred).statistic)/2)
       configs.append((score,gamma,alpha,leaf,weight,threshold))
  best=max(configs);f=SemanticFeatures().fit(rows,name);raw=f.transform(rows,name);scaler=StandardScaler().fit(raw);x=np.clip(scaler.transform(raw),-8,8);coef=kernel_fit(x,y,best[1],best[2]);tree=ExtraTreesRegressor(n_estimators=260,max_depth=22,min_samples_leaf=best[3],max_features=1.,n_jobs=3,random_state=42).fit(raw,y)
  ev=read_data('sentence_pair',name,EVAL.get(name,'test'));ze=f.transform(ev,name);p=best[4]*kernel_pred(np.clip(scaler.transform(ze),-8,8),x,coef,best[1])+(1-best[4])*tree.predict(ze);gold=np.array([r['label'] for r in ev])
  if name=='mrpc':p=p>=best[5];met={'accuracy':100*accuracy_score(gold,p),'f1':100*f1_score(gold,p)}
  else:p=np.clip(p,0,5);pr=pearsonr(gold,p).statistic;sp=spearmanr(gold,p).statistic;met={'pearson':100*pr,'spearman':100*sp,'avg_corr':50*(pr+sp)}
  validation={'grid':[{'score':100*s,'gamma':g,'alpha':al,'tree_leaf':le,'kernel_weight':w,'threshold':th} for s,g,al,le,w,th in configs],'chosen':{'gamma':best[1],'alpha':best[2],'tree_leaf':best[3],'kernel_weight':best[4],'threshold':best[5]},'num_dev':len(b),'seed':42}
 result('sentence_pair',name,3,'Expanded ordered lexical ridge/count ensemble' if name=='snli' else 'Training-derived word alignment with combinatorial token matching; RBF kernel linear solve and extra-trees ensemble',len(rows),len(ev),met,t,{'internal_validation':validation})
if __name__=='__main__':run(sys.argv[1])
