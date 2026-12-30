import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction.text import CountVectorizer

@lru_cache(8192)
def toks(s):
    return tuple(re.findall(r"\w+|[^\w\s]",s.lower()))

def inference(pair):
    a,b=map(toks,pair); x,y=set(a),set(b)
    return (["h="+w for w in b]+["hb="+l+"_"+r for l,r in zip(b,b[1:])]
            +["add="+w for w in y-x]+["match="+w for w in x&y]+["drop="+w for w in x-y]
            +["overlap="+str(int(6*len(x&y)/max(1,len(y)))),"length="+str(min(10,len(b)//2))])

def snli_model(rows,analyzer=inference):
    pairs,y=zip(*rows); y=np.array(y)
    vec=CountVectorizer(analyzer=analyzer,binary=True,min_df=3,dtype=np.float32)
    mat=vec.fit_transform(pairs)
    hits=np.stack([np.asarray(mat[y==v].sum(axis=0)).ravel() for v in range(3)])
    n=np.bincount(y)[:,None]
    logp=np.log((hits+1)/(n+2))-np.log((hits.sum(0)-hits+1)/(len(y)-n+2))
    return lambda docs: vec.transform(docs)@logp.T

def make_idf(rows):
    df=Counter()
    for (a,b),_ in rows: df.update(set(toks(a))|set(toks(b)))
    return {w:math.log((1+len(rows))/(n+1))+1 for w,n in df.items()}

def overlap(x,y):
    n=len(x&y)
    return (n/max(1,len(x|y)),n/max(1,len(x)),n/max(1,len(y)))

def similarity(pair,idf):
    a,b=pair; ta,tb=toks(a),toks(b); x,y=set(ta),set(tb)
    z=x&y
    out=list(overlap(x,y))
    ws=lambda k:sum(idf.get(w,1.) for w in k)
    weight=ws(z)
    out.extend((weight/max(1,ws(x|y)),weight/max(1,ws(x)),weight/max(1,ws(y))))
    for n in (2,3):
        gx={ta[i:i+n] for i in range(len(ta)-n+1)}; gy={tb[i:i+n] for i in range(len(tb)-n+1)}
        out.extend(overlap(gx,gy))
    for n in (2,3,4):
        l=a.lower(); r=b.lower()
        out.extend(overlap({l[i:i+n] for i in range(len(l)-n+1)},{r[i:i+n] for i in range(len(r)-n+1)}))
    nums=lambda s:{t for t in s if any(c.isdigit() for c in t)}
    out.extend((len(x),len(y),abs(len(x)-len(y)),len(z),len(nums(x)^nums(y)),
                SequenceMatcher(None,ta,tb,autojunk=False).ratio()))
    return out

def tree_fit(train,name,extra=None,leaf=6):
    idf=make_idf(train)
    def design(docs):
        return [similarity(x,idf)+(extra(x) if extra else []) for x in docs]
    x,y=zip(*train)
    cls=ExtraTreesRegressor if name=="stsb" else ExtraTreesClassifier
    model=cls(n_estimators=96,min_samples_leaf=leaf,random_state=23,n_jobs=1).fit(design(x),y)
    return lambda docs:model.predict(design(docs))

def fit(train,name):
    if name=="snli":
        score=snli_model(train)
        return lambda docs:score(docs).argmax(axis=1)
    return tree_fit(train,name)

METHOD="Relation-specific lexical Bayes for NLI; randomized trees on string similarity and weighted overlap for paraphrase and STS"

if __name__=="__main__": execute(__file__,METHOD,fit)

