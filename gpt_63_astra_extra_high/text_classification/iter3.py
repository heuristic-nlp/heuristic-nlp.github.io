import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from text_classification.iter2 import word,ridge,TfidfVectorizer
from functools import lru_cache
def METHOD(d):return 'Training-holdout stacking of lexical and log-ratio least squares with a word-boundary character 3-5 gram model'
@lru_cache(maxsize=100000)
def fragments(w):
    w='^'+w+'$'
    return tuple(w[i:i+k] for k in (3,4,5) for i in range(len(w)-k+1))
def chars(s):
    for w in re.findall(r"\w+|[^\s\w]+",s.lower()):
        yield from fragments(w)
def subwords(x,y):
    v=TfidfVectorizer(analyzer=chars,min_df=4,max_features=245000,sublinear_tf=True,dtype=np.float32)
    X=v.fit_transform(x)
    Y=np.eye(max(y)+1,dtype='f')[y]
    binary=Y.shape[1]==2
    coef,prior=ridge(X,Y[:,:1] if binary else Y,.65)
    fragments.cache_clear()
    def pred(z):
        parts=[]
        for i in range(0,len(z),1024):
            parts.append(v.transform(z[i:i+1024])@coef+prior)
        m=np.concatenate(parts,axis=0)
        return np.column_stack((m[:,0],1-m[:,0])) if binary else m
    return pred
def merge(P,abc):return sum(w*p for w,p in zip(abc,P)).argmax(1)
def fit(d,x,y):
    i,j=partition(x,d,3500)
    a,b,v,g=take(x,i),take(y,i),take(x,j),take(y,j)
    P=word(a,b)(v)+[subwords(a,b)(v)]
    options=[(s,t,10-s-t) for s in range(11) for t in range(11-s)]
    def score(w):return float(np.mean(merge(P,w)==g))
    weights=max(options,key=lambda w:(score(w),-sum((n-10/3)**2 for n in w)))
    report('inner accuracy, weights',100*score(weights),weights)
    base=word(x,y)
    character=subwords(x,y)
    return lambda z:merge(base(z)+[character(z)],weights)

if __name__=='__main__': run('text_classification',3,fit,METHOD)
