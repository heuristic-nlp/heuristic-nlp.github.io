import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from iter2 import Counts,keys,shape
from development import development_rows,record
from common import metrics,PRIMARY

@lru_cache(maxsize=100000)
def fragments(word):
    w="^"+word.lower()+"$"
    return tuple(set(w[i:i+3] for i in range(len(w)-2)))

class Evidence:
    def __init__(self,rows,tags,ner):
        self.base=Counts(rows);self.tags=tags;self.ner=ner
        self.align=[tags.index(t) for t in self.base.tags]
        loc={t:i for i,t in enumerate(tags)}
        freq=Counter(); cc=defaultdict(Counter); self.gaz=defaultdict(Counter)
        for sent,ys in rows:
            for i,(w,t) in enumerate(zip(sent,ys)):
                freq[t]+=1
                for g in fragments(w):cc[g][t]+=1
                if ner and t and t%2==1:
                    j=i+1
                    while j<len(ys) and ys[j]==t+1:j+=1
                    self.gaz[tuple(s.lower() for s in sent[i:j])][t]+=1
        prior=np.array([freq[t]+1 for t in tags],np.float32);prior/=prior.sum()
        self.char={}
        for g,c in cc.items():
            a=4*prior.copy()
            for t,n in c.items():a[loc[t]]+=n
            self.char[g]=np.log((a/a.sum())/prior)
        self.prior=prior
        self.gaz={k:v.most_common(1)[0] for k,v in self.gaz.items()}

    def features(self,s):
        n=len(s);nt=len(self.tags);base=self.base
        gx=np.zeros((n,nt),np.float32)
        low=[w.lower() for w in s]
        if self.ner:
            for i in range(n):
                for j in range(i+1,min(n,i+8)+1):
                    v=self.gaz.get(tuple(low[i:j]))
                    if v is None:continue
                    t,k=v
                    for p in range(i,j):
                        target=t if p==i else t+1
                        if target in self.tags:
                            idx=self.tags.index(target)
                            gx[p,idx]=max(gx[p,idx],np.log1p(k)*np.sqrt(j-i))
        result=[]
        for i,w in enumerate(s):
            obs=np.zeros((10,nt),np.float32)
            for k,(lookup,feature) in enumerate(zip(base.tables,keys(s,i))):
                a=lookup.get(feature)
                if a is not None:obs[k,self.align]=a
            char=np.zeros(nt,np.float32);grams=fragments(w)
            for g in grams:
                if g in self.char:char+=self.char[g]
            char/=max(1,len(grams))**.5
            flags=[len(w),w.islower(),w.isupper(),w.istitle(),sum(c.isdigit() for c in w),
                   w.startswith("@"),w.startswith("#"),i==0,i==n-1,
                   i>0 and s[i-1].istitle(),i+1<n and s[i+1].istitle(),len(shape(w))]
            result.append(np.concatenate((obs.ravel(),char,gx[i],flags)))
        return np.asarray(result,np.float32)

def fit(train,name):
    ner=name!="ud_ewt_pos"
    sub,dev=development_rows(train,"sequence_labeling")
    tags=sorted({t for _,ys in sub for t in ys})
    rng=np.random.default_rng(100)
    order=rng.permutation(len(sub))
    X=[];Y=[]
    for fold in (0,1):
        base=Evidence([sub[i] for i in order[fold::2]],tags,ner)
        for i in order[1-fold::2]:
            s,y=sub[i];X.append(base.features(s));Y.extend(y)
        del base
    trees=ExtraTreesClassifier(n_estimators=56,min_samples_leaf=2,max_features=.55,random_state=310,
                               n_jobs=1).fit(np.concatenate(X),Y)
    del X,Y
    def emissions(base,docs):
        for i in range(0,len(docs),96):
            seqs=docs[i:i+96]; X=[base.features(s) for s in seqs]
            ps=trees.predict_proba(np.concatenate(X));offset=0
            for s in seqs:
                nt=len(s);pr=ps[offset:offset+nt];offset+=nt
                a=np.full((nt,len(base.base.tags)),.0005)
                for k,t in enumerate(trees.classes_):
                    if t in base.base.tags:a[:,base.base.tags.index(t)]+=pr[:,k]
                yield np.log(a),base.base.emit(s)
    def decode(base,item,param):
        logtree,raw=item; wt,bonus,trans=param
        v=logtree+wt*raw
        if ner:v[:,np.array(base.base.tags)!=0]+=bonus
        return base.base.decode(v,trans)
    base=Evidence(sub,tags,ner)
    held=list(emissions(base,[s for s,y in dev]))
    trials=[]
    for weight in (0.,.16):
        for bonus in ((0.,1.,2.,3.) if ner else (0.,)):
            for trans in (.2,.65):
                cfg=(weight,bonus,trans)
                p=[decode(base,v,cfg) for v in held]
                score=metrics("sequence_labeling",name,[y for _,y in dev],p)[PRIMARY[name]]
                trials.append((score,cfg))
    _,cfg=max(trials,key=lambda t:t[0])
    record(3,"sequence_labeling",name,dict(dev_n=len(dev),choices=trials,chosen=cfg))
    del base
    final=Evidence(train,tags,ner)
    return lambda docs:(decode(final,v,cfg) for v in emissions(final,docs))

METHOD="Cross-fitted lexical, character and training-gazetteer evidence calibrated by randomized trees and decoded with Viterbi"

if __name__=="__main__": execute(__file__,METHOD,fit)

