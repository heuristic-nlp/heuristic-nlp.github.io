import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import re
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np

@lru_cache(100000)
def shape(w):
    s="".join("A" if t.isupper() else "a" if t.islower() else "0" if t.isdigit() else t for t in w)
    return re.sub(r"(.)\1+",r"\1",s)[:18]

def keys(s,i):
    w=s[i]; k=w.lower()
    l=s[i-1].lower() if i else "^"; r=s[i+1].lower() if i+1<len(s) else "$"
    return (w,k,k[-3:],k[-2:],k[:2],shape(w),l,r,(shape(w),l),(shape(w),r))

class Counts:
    def __init__(self,rows):
        self.tags=sorted({t for _,y in rows for t in y})
        index={t:i for i,t in enumerate(self.tags)}
        self.counters=[defaultdict(Counter) for _ in range(10)]
        n=len(index)
        trans=np.full((n+1,n),0.25); prior=np.ones(n)
        for s,y in rows:
            last=n
            for i,t in enumerate(y):
                c=index[t]; prior[c]+=1; trans[last,c]+=1; last=c
                for m,k in zip(self.counters,keys(s,i)): m[k][c]+=1
        self.prior=prior/prior.sum()
        self.trans=np.log(trans/trans.sum(axis=1,keepdims=True))
        weights=(1.55,1.3,.65,.38,.36,.70,.60,.60,.47,.47)
        self.tables=[]
        for counter,w in zip(self.counters,weights):
            tab={}
            for k,counts in counter.items():
                a=3*self.prior.copy()
                for c,v in counts.items(): a[c]+=v
                tab[k]=np.asarray(w*np.log((a/a.sum())/self.prior),dtype=np.float32)
            self.tables.append(tab)
        self.counters=None

    def emit(self,s):
        scores=np.tile(np.log(self.prior),(len(s),1))
        for i in range(len(s)):
            for table,k in zip(self.tables,keys(s,i)):
                value=table.get(k)
                if value is not None: scores[i]+=value
        return scores

    def decode(self,em,weight=1):
        trans=self.trans*weight
        current=em[0]+trans[-1]; back=[]
        for row in em[1:]:
            v=current[:,None]+trans[:-1]
            back.append(v.argmax(axis=0)); current=row+v.max(axis=0)
        path=[int(current.argmax())]
        for b in reversed(back): path.append(int(b[path[-1]]))
        return [self.tags[i] for i in reversed(path)]

def fit(train,name):
    latent=Counts(train)
    return lambda docs: [latent.decode(latent.emit(s)) for s in docs]

METHOD="Smoothed lexical, shape and neighboring-word evidence with tag-bigram Viterbi decoding"

if __name__=="__main__": execute(__file__,METHOD,fit)

