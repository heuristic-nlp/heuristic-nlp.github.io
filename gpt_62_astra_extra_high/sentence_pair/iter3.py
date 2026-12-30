import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
from collections import Counter
from functools import lru_cache
import math
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from scipy.optimize import linear_sum_assignment
from iter2 import inference,toks,similarity,make_idf
from block_ridge import BlockRidge
from common import metrics,PRIMARY
from development import development_rows,record

def nli(rows):
    vocab=Counter()
    for (a,b),y in rows:
        vocab.update(set(toks(a))|set(toks(b)))
    frequent={w for w,n in vocab.most_common(4500)}
    def analyzer(pair):
        a,b=map(toks,pair);x,y=set(a),set(b)
        yield from inference(pair)
        missing=list(dict.fromkeys(t for t in a if t not in y and t in frequent))[:7]
        added=list(dict.fromkeys(t for t in b if t not in x and t in frequent))[:7]
        for t in missing:
            for u in added: yield "pair="+t+"|"+u
        mask=["=" if t in x else "+" for t in b]
        for i in range(len(b)-1):
            yield "relation="+mask[i]+b[i]+"_"+mask[i+1]+b[i+1]
        for t in b:
            if len(t)>4:yield "ending="+t[-4:]
    return BlockRidge(rows,analyzer,768)

@lru_cache(100000)
def grams(t):
    s="^"+t+"$"
    return set(s[i:i+3] for i in range(max(1,len(s)-2)))

class AlignPair:
    def __init__(self,rows,name):
        self.idf=make_idf(rows)
        co=Counter();marg=Counter()
        for (a,b),y in rows:
            if y <= (2.5 if name=="stsb" else 0):continue
            x,z=set(toks(a)),set(toks(b))
            for t in x-z:
                for u in z-x:
                    co[t,u]+=1;co[u,t]+=1
                    marg[t]+=1;marg[u]+=1
        normal=sum(marg.values()) or 1
        self.pair={(w,u):max(0.,min(.98,(v/(v+2))*math.log1p(v*normal/(marg[w]*marg[u]))/3)) for (w,u),v in co.items()}
    def vector(self,p):
        x,y=[list(dict.fromkeys(toks(t))) for t in p]
        if not x or not y:return similarity(p,self.idf)+[0.]*7
        mat=np.empty((len(x),len(y)))
        for i,w in enumerate(x):
            for j,u in enumerate(y):
                if w==u: mat[i,j]=1.;continue
                g,h=grams(w),grams(u)
                morph=len(g&h)/max(1,len(g|h))
                mat[i,j]=max(morph,self.pair.get((w,u),0.))
        a,b=linear_sum_assignment(-mat)
        dx,dy=mat.max(1),mat.max(0)
        wx=[self.idf.get(t,1.) for t in x];wy=[self.idf.get(t,1.) for t in y]
        return similarity(p,self.idf)+[dx.mean(),dy.mean(),np.average(dx,weights=wx),np.average(dy,weights=wy),
                                      mat[a,b].sum()/max(len(x),len(y)),dx.min(),dy.min()]

class PairModel:
    def __init__(self,rows,name):
        self.encoder=AlignPair(rows,name)
        inputs,y=zip(*rows);X=np.asarray([self.encoder.vector(p) for p in inputs]);y=np.asarray(y)
        self.tree=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,n_jobs=1,random_state=28).fit(X,y)
        self.mean=X.mean(axis=0);self.scale=np.maximum(X.std(0),1e-5);self.offset=float(y.mean())
        z=(X-self.mean)/self.scale
        idx=np.random.default_rng(29).choice(len(z),min(650,len(z)),replace=False)
        self.land=z[idx]; k=self.kernel(z); g=k.T@k
        g.flat[::len(g)+1]+=.6
        self.coef=cho_solve(cho_factor(g),k.T@(y-self.offset))
    def kernel(self,z):
        return np.exp(-cdist(z,self.land,"sqeuclidean")/(2*z.shape[1]))
    def scores(self,docs):
        X=np.asarray([self.encoder.vector(p) for p in docs])
        return self.tree.predict(X),self.offset+self.kernel((X-self.mean)/self.scale)@self.coef

def fit(train,name):
    sub,dev=development_rows(train,"sentence_pair",2200)
    if name=="snli":
        trial=nli(sub);mix,quality=trial.choose(dev);del trial
        record(3,"sentence_pair",name,dict(dev_n=len(dev),ridge_mix=mix,dev_accuracy=quality))
        model=nli(train)
        return lambda docs:model.predict(docs,mix)
    trial=PairModel(sub,name)
    x,y=zip(*dev);a,b=trial.scores(x);choices=[]
    def decide(z,t):
        return (z>=t).astype(int) if name=="mrpc" else np.clip(z,0,5)
    for w in (0.,.3,.6,1.):
        for t in ((.44,.5,.56) if name=="mrpc" else (.5,)):
            p=decide((1-w)*a+w*b,t)
            v=metrics("sentence_pair",name,y,p)[PRIMARY.get(name,"accuracy")]
            choices.append((float(v),w,t))
    _,w,t=max(choices,key=lambda x:x[0]);del trial
    record(3,"sentence_pair",name,dict(dev_n=len(dev),choices=choices,kernel_weight=w,cutoff=t))
    model=PairModel(train,name)
    def pred(docs):
        a,b=model.scores(docs)
        return decide((1-w)*a+w*b,t)
    return pred

METHOD="Cross-sentence lexical interactions with exact ridge for inference; learned lexical alignment plus tree and kernel regression for similarity"

if __name__=="__main__": execute(__file__,METHOD,fit)

