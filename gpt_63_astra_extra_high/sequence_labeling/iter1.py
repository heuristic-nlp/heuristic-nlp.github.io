import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

def METHOD(d):return 'Lexical majority tags backed off to case, suffix and token class'
def keys(w):
    return (w,w.lower(),(w[:1].isupper(),w[-3:].lower()),(w.isupper(),w.istitle(),any(a.isdigit() for a in w),w.isalpha()))
def fit(d,x,y):
    t=[defaultdict(Counter) for _ in range(4)]
    for sent,seq in zip(x,y):
        for w,l in zip(sent,seq):
            for m,k in zip(t,keys(w)):m[k][l]+=1
    tables=[{k:v.most_common(1)[0][0] for k,v in m.items() if i!=2 or sum(v.values())>=3} for i,m in enumerate(t)]
    def tag(w):
        for m,k in zip(tables,keys(w)):
            if k in m:return m[k]
        return 'NOUN' if d=='ud_ewt_pos' else 'O'
    return lambda z:[[tag(w) for w in s] for s in z]

if __name__=='__main__': run('sequence_labeling',1,fit,METHOD)
