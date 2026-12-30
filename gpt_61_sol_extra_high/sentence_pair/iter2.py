import sys,time,re,gc,importlib.util,difflib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from linear_algebra import CountRatioRidge
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from sklearn.metrics import accuracy_score,f1_score
from scipy.stats import pearsonr,spearmanr
spec=importlib.util.spec_from_file_location('pair_baseline',Path(__file__).with_name('iter1.py'));base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def nli_features(r):
 a=tok(r['premise']);b=tok(r['hypothesis']);sa=set(a);sb=set(b)
 feats=['p='+w for w in a]+['h='+w for w in b]+['s='+w for w in sa&sb]+['dh='+w for w in sb-sa]+['dp='+w for w in sa-sb]
 feats+=['h2='+u+'~'+v for u,v in zip(b[:-1],b[1:])]+['p2='+u+'~'+v for u,v in zip(a[:-1],a[1:])]
 feats+=['x='+u+'~'+v for u in list(dict.fromkeys(w for w in a if w not in sb))[:6] for v in list(dict.fromkeys(w for w in b if w not in sa))[:6]]
 overlap=len(sa&sb)/max(1,len(sb));feats+=['ov='+str(int(overlap*10)),'dl='+str(np.clip(len(a)-len(b),-10,10))]
 return ' '.join(feats)
class PairFeatures:
 def fit(self,rows,name):
  text=[s for r in rows for s in pair_fields(r,name)];self.word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True).fit(text);self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=70000,sublinear_tf=True).fit(text);return self
 def transform(self,rows,name):
  pairs=[pair_fields(r,name) for r in rows];a=[x for x,y in pairs];b=[y for x,y in pairs];x=np.array([base.lexical(u,v) for u,v in pairs],float)
  out=[x]
  for vec in [self.word,self.char]:
   p=vec.transform(a);q=vec.transform(b);out.append(np.asarray(p.multiply(q).sum(axis=1)))
  more=[]
  for u,v in pairs:
   aa=tok(u);bb=tok(v);sm=difflib.SequenceMatcher(None,aa,bb,autojunk=False);blocks=sm.get_matching_blocks();sizes=sorted([z.size for z in blocks],reverse=True)+[0,0];caps=lambda s:set(re.findall(r'\b[A-Z][\w]+',s));ca=caps(u);cb=caps(v)
   more.append([sm.ratio(),difflib.SequenceMatcher(None,u.lower(),v.lower(),autojunk=False).ratio(),sizes[0]/max(1,len(aa),len(bb)),sum(z.size*z.size for z in blocks)/max(1,len(aa)*len(bb)),len(ca&cb)/max(1,len(ca|cb)),len(ca^cb),float(u[:1]==v[:1])])
  return np.hstack(out+[np.array(more)])
def run(name):
 t=time.time();rows=read_data('sentence_pair',name,'train');y=np.array([r['label'] for r in rows]);a,b=internal_split(len(rows));validation={}
 if name=='snli':
  params=dict(token_pattern=r'\S+',min_df=4,max_features=300000,binary=True,dtype=np.float64)
  v=CountVectorizer(**params);x=v.fit_transform(nli_features(rows[i]) for i in a);z=v.transform(nli_features(rows[i]) for i in b);scores=[]
  for alpha in [1.,4.]:
   m=CountRatioRidge().fit(x,y[a],alpha);scores.append(float(accuracy_score(y[b],m.predict(z))))
  alpha=[1.,4.][int(np.argmax(scores))];del m,x,z;gc.collect();v=CountVectorizer(**params);x=v.fit_transform(nli_features(r) for r in rows);m=CountRatioRidge().fit(x,y,alpha)
  ev=read_data('sentence_pair',name,'test');p=m.predict(v.transform(nli_features(r) for r in ev));met={'accuracy':100*accuracy_score([r['label'] for r in ev],p)};validation={'alpha_grid':[1.,4.],'accuracy':scores,'chosen_alpha':alpha,'num_dev':len(b),'seed':42}
 else:
  tr=[rows[i] for i in a];dv=[rows[i] for i in b];f=PairFeatures().fit(tr,name);x=f.transform(tr,name);z=f.transform(dv,name);scores=[]
  cls=ExtraTreesRegressor if name=='stsb' else ExtraTreesClassifier
  for leaf in [4,12,30]:
   m=cls(n_estimators=180,max_depth=20,min_samples_leaf=leaf,max_features=1.,n_jobs=3,random_state=42).fit(x,y[a]);p=m.predict(z)
   score=(pearsonr(y[b],p).statistic+spearmanr(y[b],p).statistic)/2 if name=='stsb' else accuracy_score(y[b],p);scores.append(float(score))
  leaf=[4,12,30][int(np.argmax(scores))];f=PairFeatures().fit(rows,name);x=f.transform(rows,name);m=cls(n_estimators=220,max_depth=20,min_samples_leaf=leaf,max_features=1.,n_jobs=3,random_state=42).fit(x,y)
  ev=read_data('sentence_pair',name,EVAL.get(name,'test'));p=m.predict(f.transform(ev,name));gold=np.array([r['label'] for r in ev])
  if name=='mrpc':met={'accuracy':100*accuracy_score(gold,p),'f1':100*f1_score(gold,p)}
  else:
   pr=pearsonr(gold,p).statistic;sp=spearmanr(gold,p).statistic;met={'pearson':100*pr,'spearman':100*sp,'avg_corr':50*(pr+sp)}
  validation={'leaf_grid':[4,12,30],'scores':scores,'chosen_leaf':leaf,'num_dev':len(b),'seed':42}
 result('sentence_pair',name,2,'Lexical cross-features and count-ratio ridge linear algebra' if name=='snli' else 'Extra-trees on training-only word/character TF-IDF similarity and alignment features',len(rows),len(ev),met,t,{'internal_validation':validation})
if __name__=='__main__':run(sys.argv[1])
