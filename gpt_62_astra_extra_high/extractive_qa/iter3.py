import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
from collections import Counter
import re
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from iter2 import SpanModel,context,question,shape,TOKEN
from development import development_rows,record
from common import qa_score

def datafold(rows):
    from zlib import crc32
    a=[];b=[]
    for x,y in rows:
        (b if crc32(("rank:"+x[1]).encode())%6==0 else a).append((x,y))
    rng=np.random.default_rng(236)
    if len(b)>6200:b=[b[i] for i in rng.choice(len(b),6200,replace=False)]
    return a,b

def stem(w):
    return w[:max(4,len(w)-2)] if len(w)>4 else w

class Rerank:
    def __init__(self,base,rows,name):
        self.base=base;self.name=name
        types=Counter(question(x[0])[0] for x,y in rows)
        self.types=[w for w,c in types.most_common(12)]
        X=[];Y=[]
        for x,ans in rows:
            spans,f=self.features(x)
            X.extend(f);Y.extend([qa_score(s,ans,name=="squad_v2")[1] for s in spans])
        self.model=ExtraTreesRegressor(n_estimators=52,min_samples_leaf=14,max_features=.85,
                                       random_state=26,n_jobs=1).fit(np.asarray(X,np.float32),Y)

    def features(self,x):
        q,c=x; q1,q2,qw=question(q)
        rows=self.base.candidates(q,c)
        low,typ,starts,ends,cuts,info=context(c)
        scores={v[0]:list(v[1:]) for v in reversed(rows)}
        qs=[stem(t.lower()) for t in TOKEN.findall(q)]
        qbigrams=set(zip(qs,qs[1:]))
        qstem={stem(w) for w in qw}
        total_weight=max(1.,sum(self.base.idf.get(w,1) for w in qw))
        def evidence(l,r):
            words=set(low[l:r])
            return sum(self.base.idf.get(w,1) for w in words&qw)/total_weight
        best=sorted(((evidence(l,r),l,r) for l,r in zip(cuts,cuts[1:]) if r>l),reverse=True)[:2]
        for ov,l,r in best:
            full=c[starts[l]:ends[r-1]]
            scores.setdefault(full,[0.,ov,0.,0.,0.,0.,0.])
            for clause in re.split(r"[,;:()]|\s[–—]\s",full):
                clause=clause.strip(" \t.")
                if clause:scores.setdefault(clause,[0.,ov,0.,0.,0.,0.,0.])
        if self.name=="squad_v2":scores[""]=[0.]*7
        spans=list(scores)
        qvec=[float(q1==v) for v in self.types]
        top=rows[0]
        f=[]
        for s in spans:
            a=TOKEN.findall(s); w={t.lower() for t in a}
            offset=c.find(s) if s else -1
            pre=TOKEN.findall(c[max(0,offset-110):max(0,offset)])[-12:] if s else []
            post=TOKEN.findall(c[offset+len(s):offset+len(s)+110])[:12] if s else []
            nearby=[stem(t.lower()) for t in pre+post]
            around=set(nearby)&qstem
            pairhit=sum((u,v) in qbigrams for u,v in zip(nearby,nearby[1:]))
            f.append(scores[s]+[top[1],top[2],top[1]-scores[s][0],float(s==top[0]),float(not s),
                     len(a),len(s),offset/max(1,len(c)),len(qw),len(low),len(w&qw),len(around),pairhit,
                     sum(t[:1].isupper() for t in a)/max(1,len(a)),sum(t.isdigit() for t in a)/max(1,len(a)),
                     float(bool(a) and a[0].istitle()),float(bool(a) and a[-1].istitle()),
                     c.count(s) if s else 0, len(qstem&{stem(t) for t in w}),float(s in q)]+qvec)
        return spans,f

    def raw(self,docs):
        for i in range(0,len(docs),48):
            batch=[self.features(x) for x in docs[i:i+48]]
            vals=self.model.predict(np.asarray([v for ss,fs in batch for v in fs],np.float32))
            pos=0
            for ss,fs in batch:
                v=vals[pos:pos+len(ss)];pos+=len(ss)
                prior=np.array([float(f[10]) for f in fs])
                yield ss,v,prior

def select(raw,mix,margin):
    ss,v,prior=raw
    rank=v+mix*prior+np.array([margin if s=="" else 0 for s in ss])
    return ss[int(rank.argmax())]

def fit(train,name):
    sub,dev=development_rows(train,"extractive_qa",600)
    base_rows,rank_rows=datafold(sub)
    rr=Rerank(SpanModel(base_rows),rank_rows,name)
    outputs=list(rr.raw([x for x,y in dev]))
    trials=[]
    for mix in (0.,.025,.075):
        for margin in ((-.12,-.06,0.,.06,.12) if name=="squad_v2" else (0.,)):
            avg=np.mean([qa_score(select(p,mix,margin),y,name=="squad_v2")[1] for p,(_,y) in zip(outputs,dev)])
            trials.append((float(avg),mix,margin))
    score,mix,margin=max(trials,key=lambda z:z[0])
    record(3,"extractive_qa",name,dict(dev_n=len(dev),reranker_train=len(rank_rows),candidates=trials,
                                        first_span_bonus=mix,null_margin=margin))
    # Refit boundary statistics on every train passage after model selection.
    rr.base=SpanModel(train)
    return lambda docs:(select(p,mix,margin) for p in rr.raw(docs))

METHOD="Passage-disjoint training of a randomized-tree expected-F1 span reranker, with sentence, clause and null candidates"

if __name__=="__main__": execute(__file__,METHOD,fit)

