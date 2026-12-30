import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sequence_labeling.iter2 import learn,decode,form
from sklearn.ensemble import ExtraTreesClassifier
def METHOD(d):return 'Out-of-fold morphological and context frequency trees stacked with sparse token scores and constrained Viterbi'
def fields(x):
    for s in x:
        low=['^']+[w.lower() for w in s]+['$']
        types=['^']+[form(w) for w in s]+['$']
        for i,w in enumerate(s,1):
            a,b,c=types[i-1:i+2]
            t=low[i]
            yield (w,t,(b,i==1),t[-1:],t[-2:],t[-3:],t[-4:],(b,t[:2]),(b,t[-2:]),(a,b,c),(low[i-1],b),(b,low[i+1]),low[i-1],low[i+1],(a,b),(b,c))
def numeric(x):
    return np.array([[len(w),w.isupper(),w.istitle(),w.islower(),w.isdigit(),w.isalpha(),'-' in w,'.' in w,any(c.isdigit() for c in w),w.startswith('@'),w.startswith('#'),i==0,i==len(s)-1,len(s),i/len(s)] for s in x for i,w in enumerate(s)],dtype='f')
def encode(train,vals=None):
    if vals is None:vals={}
    ids=np.fromiter((vals.setdefault(t,len(vals)) for t in train),np.int32)
    return ids,vals
def train_trees(x,y,tags):
    lab={t:i for i,t in enumerate(tags)}
    target=np.array([lab[t] for s in y for t in s])
    n=len(target)
    m=len(tags)
    folds=np.repeat(np.random.default_rng(7).integers(0,4,len(x)),[len(s) for s in x])
    docs=list(fields(x))
    arrays=[]
    tables=[]
    for col in zip(*docs):
        idx,v=encode(col)
        counts=np.zeros((len(v)+1,m),dtype='f')
        np.add.at(counts,(idx,target),1)
        tables.append((v,counts))
        features=np.empty((n,m+1),dtype='f')
        for f in range(4):
            mask=folds==f
            held=np.zeros_like(counts)
            np.add.at(held,(idx[mask],target[mask]),1)
            stats=counts[idx[mask]]-held[idx[mask]]
            mass=stats.sum(1)
            features[mask,:m]=stats/(mass[:,None]+.15)
            features[mask,m]=np.log1p(mass)
        arrays.append(features)
    del docs
    X=np.hstack(arrays+[numeric(x)])
    del arrays
    tree=ExtraTreesClassifier(n_estimators=54,max_features='sqrt',max_depth=27,min_samples_leaf=3,n_jobs=1,random_state=117)
    tree.fit(X,target)
    def pred(z):
        arrays=[]
        for vals,(v,counts) in zip(zip(*fields(z)),tables):
            ids=np.fromiter((v.get(t,-1) for t in vals),np.int32)
            stats=counts[ids]
            mass=stats.sum(1)
            arrays.extend([stats/(mass[:,None]+.15),np.log1p(mass[:,None])])
        return tree.predict_proba(np.hstack(arrays+[numeric(z)]))
    return pred
def train(x,y):
    linear=learn(x,y)
    tags=sorted({t for s in y for t in s})
    forest=train_trees(x,y,tags)
    def predict(z):
        a,labels,tr=linear(z)
        assert labels==tags
        b=forest(z)
        return a,b,tags,tr
    return predict
def fit(d,x,y):
    i,j=partition(x,d,850)
    z,g=take(x,j),take(y,j)
    a,b,tags,tr=train(take(x,i),take(y,i))(z)
    best=(-1,None)
    for alpha in (.0,.35,.7,1.):
        raw=alpha*a+(1-alpha)*b
        for t in (0.,.03,.07,.12):
            for bias in ([0.,-.16,-.32,-.48,-.64] if 'O' in tags else [0.]):
                pred=decode(raw,z,tags,tr,t,bias)
                score=metrics('sequence_labeling',d,g,pred)[PRIMARY[d]]
                if score>best[0]:best=(score,(alpha,t,bias))
    report('inner primary,linear,transition,background',best)
    alpha,t,bias=best[1]
    model=train(x,y)
    def predict(z):
        u,v,labels,tr=model(z)
        return decode(alpha*u+(1-alpha)*v,z,labels,tr,t,bias)
    return predict

if __name__=='__main__': run('sequence_labeling',3,fit,METHOD)
