import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import math
import re
from bisect import bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from common import qa_score
from development import development_rows,record

TOKEN=re.compile(r"\w+(?:['’]\w+)?|[^\w\s]")
@lru_cache(100000)
def shape(w):
    if w.isdigit(): return "DIG"+str(min(5,len(w)))
    if w.isupper() and w.isalpha(): return "UP"
    if w.istitle(): return "Title"
    if w.islower(): return "low"
    if not w.isalnum(): return w if len(w)==1 else "mix"
    return "mix"

@lru_cache(1024)
def context(s):
    matches=list(TOKEN.finditer(s))
    w=[m.group() for m in matches]; low=[t.lower() for t in w]; typ=[shape(t) for t in w]
    starts=[m.start() for m in matches]; ends=[m.end() for m in matches]
    cuts=[0]+[i+1 for i,t in enumerate(w[:-1]) if t in (".","?","!") or "\n" in s[ends[i]:starts[i+1]]]+[len(w)]
    info=[(low[i],typ[i],low[i-1] if i else "^",low[i+1] if i+1<len(w) else "$",
           typ[i-1] if i else "^",typ[i+1] if i+1<len(w) else "$") for i in range(len(w))]
    return low,typ,starts,ends,cuts,info

def question(q):
    w=[t.lower() for t in TOKEN.findall(q) if t.isalnum()]
    return (w[0] if w else "", " ".join(w[:2]),frozenset(w))

def features(z):
    w,t,l,r,lt,rt=z
    return (("type",t),("w",w),("l",l),("r",r),("lt",lt,t),("rt",t,rt))

class SpanModel:
    def __init__(self,rows):
        rng=np.random.default_rng(123)
        # Compare observed gold boundaries with random positions from the same passage.
        counts=defaultdict(lambda:np.zeros(3)); lengths=defaultdict(Counter)
        self.idf=Counter(); seen=set()
        for (q,c),ans in rows:
            low,typ,start,end,cuts,info=context(c)
            if c not in seen:
                self.idf.update(set(low)); seen.add(c)
            if not ans["text"] or not low: continue
            a=ans["answer_start"][0]; b=a+len(ans["text"][0])
            i=max(0,bisect_right(start,a)-1); j=max(i,bisect_right(start,b-1)-1)
            q1,q2,_=question(q)
            for key in ("",q1,q2): lengths[key][j-i+1]+=1
            for ix,col in [(i,1),(j,2)]+[(int(k),0) for k in rng.integers(len(low),size=5)]:
                for f in features(info[ix]):
                    for key in ("",q1,q2): counts[(key,f)][col]+=1
        self.idf={w:math.log((len(seen)+1)/(n+1))+1 for w,n in self.idf.items()}
        self.odds={k:(math.log((5*s+4)/(bg+4)),math.log((5*e+4)/(bg+4))) for k,(bg,s,e) in counts.items()}
        self.lengths=lengths

    def candidates(self,q,c):
        low,typ,starts,ends,cuts,info=context(c)
        if not low: return [("",0.,0.,0.,0.,0.,0.,0.)]
        q1,q2,qw=question(q)
        weights={w:self.idf.get(w,1.) for w in qw}
        denom=sum(weights.values()) or 1.
        sent=[]
        for l,r in zip(cuts,cuts[1:]):
            if r<=l: continue
            hits=sum(weights[w] for w in sorted(set(low[l:r])&qw))
            sent.append((hits/denom,l,r))
        out=[]
        length=self.lengths.get(q2) or self.lengths.get(q1) or self.lengths[""]
        for ov,l,r in sorted(sent,reverse=True)[:3]:
            rows=info[l:r]; n=len(rows)
            st=np.zeros(n); en=np.zeros(n)
            for i,z in enumerate(rows):
                for f in features(z):
                    for k,wt in (("",.18),(q1,.28),(q2,.19)):
                        a,b=self.odds.get((k,f),(0.,0.))
                        st[i]+=wt*a; en[i]+=wt*b
            weights_here=np.array([weights.get(w,0) for w in low[l:r]])
            local=np.convolve(weights_here,np.ones(15),mode="full")[7:7+n]/denom
            st+=1.8*local; en+=1.8*local
            overlap=np.r_[0,np.cumsum([float(t in qw) for t in low[l:r]])]
            for size in range(1,min(14,n)+1):
                m=n-size+1
                lp=math.log((length[size]+1)/(sum(length.values())+20))
                copy=(overlap[size:]-overlap[:-size])/size
                score=st[:m]+en[size-1:]+.85*lp+8*ov-3*copy
                take=min(2,m)
                for i in np.argpartition(score,-take)[-take:]:
                    j=i+size-1
                    out.append((c[starts[l+i]:ends[l+j]],float(score[i]),ov,float(st[i]),float(en[j]),lp,float(copy[i]),float(local[i])))
        return sorted(out,key=lambda t:-t[1])[:20]

    def best(self,x):
        v=self.candidates(*x)[0]
        return v[0],v[2]

def choose_null(pairs,gold):
    value=np.asarray([p[1] for p in pairs])
    non=np.array([qa_score(p[0],y,True)[1] for p,y in zip(pairs,gold)])
    null=np.array([qa_score("",y,True)[1] for y in gold])
    thresholds=np.r_[-1.,np.quantile(value,np.arange(0,1.01,.05)),value.max()+1]
    scores=[float(np.where(value<t,null,non).mean()) for t in thresholds]
    i=int(np.argmax(scores))
    return float(thresholds[i]),scores[i]

def fit(train,name):
    threshold=-1
    if name=="squad_v2":
        sub,dev=development_rows(train,"extractive_qa",450)
        trial=SpanModel(sub)
        predictions=[trial.best(x) for x,_ in dev]
        threshold,score=choose_null(predictions,[y for _,y in dev])
        record(2,"extractive_qa",name,dict(dev_n=len(dev),null_cutoff=threshold,dev_f1=score*100))
        del trial
    model=SpanModel(train)
    def predict(docs):
        for x in docs:
            s,v=model.best(x)
            yield s if v>=threshold else ""
    return predict

METHOD="Question-conditioned answer-boundary likelihoods and IDF sentence retrieval, with train-held-out abstention for SQuAD v2"

if __name__=="__main__": execute(__file__,METHOD,fit)

