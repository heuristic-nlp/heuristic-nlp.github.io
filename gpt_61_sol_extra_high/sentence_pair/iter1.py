import sys,time,difflib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score,f1_score
from scipy.stats import pearsonr,spearmanr
from scipy.linalg import solve

def lexical(a,b):
 aa=tok(a); bb=tok(b); sa=set(aa); sb=set(bb); inter=len(sa&sb)
 ca=Counter(aa); cb=Counter(bb); ov=sum((ca&cb).values()); union=max(1,len(sa|sb))
 num=lambda s:set(re.findall(r'\d+(?:\.\d+)?',s))
 na=num(a);nb=num(b)
 vals=[len(aa),len(bb),len(a),len(b),inter/union,inter/max(1,len(sa)),inter/max(1,len(sb)),2*ov/max(1,len(aa)+len(bb)),abs(len(aa)-len(bb))/max(1,len(aa)+len(bb)),float(sa==sb),len(na&nb),len(na^nb),float(na==nb)]
 for n in [2,3]:
  ga=set(zip(*[aa[i:] for i in range(n)]));gb=set(zip(*[bb[i:] for i in range(n)])); c=len(ga&gb)
  vals += [c/max(1,len(ga|gb)),c/max(1,len(ga)),c/max(1,len(gb))]
 return vals

def nli_text(r):
 a=tok(r['premise']);b=tok(r['hypothesis']);sa=set(a);sb=set(b)
 return ' '.join(['p_'+w for w in a]+['h_'+w for w in b]+['s_'+w for w in sa&sb]+['d_'+w for w in sb-sa])

def run(name):
 t=time.time();rows=read_data('sentence_pair',name,'train');y=np.array([r['label'] for r in rows])
 if name=='snli':
  v=CountVectorizer(token_pattern=r'\S+',max_features=180000,min_df=3,binary=True)
  x=v.fit_transform(nli_text(r) for r in rows);m=ComplementNB(alpha=1.).fit(x,y)
  ev=read_data('sentence_pair',name,'test');p=m.predict(v.transform(nli_text(r) for r in ev))
  met={'accuracy':100*accuracy_score([r['label'] for r in ev],p)}
 else:
  x=np.array([lexical(*pair_fields(r,name)) for r in rows]);mean=x.mean(0);std=x.std(0)+1e-8;x=np.c_[np.ones(len(x)),(x-mean)/std]
  target=y if name=='stsb' else y*2.-1
  coef=solve(x.T@x+np.eye(x.shape[1])*10,x.T@target,assume_a='pos')
  ev=read_data('sentence_pair',name,EVAL.get(name,'test'));z=np.array([lexical(*pair_fields(r,name)) for r in ev]);p=np.c_[np.ones(len(z)),(z-mean)/std]@coef;gold=np.array([r['label'] for r in ev])
  if name=='mrpc':p=(p>0).astype(int);met={'accuracy':100*accuracy_score(gold,p),'f1':100*f1_score(gold,p)}
  else:
   p=np.clip(p,0,5);pr=pearsonr(gold,p).statistic;sp=spearmanr(gold,p).statistic;met={'pearson':100*pr,'spearman':100*sp,'avg_corr':50*(pr+sp)}
 result('sentence_pair',name,1,'Prefixed bag-of-words complement NB' if name=='snli' else 'Exact ridge linear algebra on lexical overlap and number agreement',len(rows),len(ev),met,t)
if __name__=='__main__':run(sys.argv[1])
