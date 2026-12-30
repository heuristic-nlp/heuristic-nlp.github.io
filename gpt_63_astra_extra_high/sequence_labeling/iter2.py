import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse.linalg import lsqr
def METHOD(d):return 'Sparse least-squares context tagger and transition PMI Viterbi with training-only BIO calibration'
def form(t):
    return re.sub(r'(.)\1+',r'\1',''.join('A' if a.isupper() else 'a' if a.islower() else '9' if a.isdigit() else a for a in t))[:12]
def feats(s):
    lower=['^','^']+[t.lower() for t in s]+['$','$']
    sh=['^','^']+[form(t) for t in s]+['$','$']
    for j,w in enumerate(s,2):
        v=lower[j]
        a,b,c,d,e=sh[j-2:j+3]
        yield ['w'+w,'v'+v,'s'+c,'pw'+lower[j-1],'nw'+lower[j+1],'l'+b,'r'+d,'ll'+a,'rr'+e,'ls'+b+'|'+c,'sr'+c+'|'+d,'t'+b+'|'+c+'|'+d,'p2'+lower[j-2],'n2'+lower[j+2],'ini'+str(j==2)+c,'end'+str(j==len(s)+1)+c,'a'+v[:2],'b'+v[:3],'up'+c+v[-2:]]+['x'+str(k)+v[-k:] for k in (1,2,3,4) if len(v)>=k]
def identity(x):return x
def data(x):
    for sent in x:yield from feats(sent)
def transitions(y,tags):
    m=len(tags)
    lab={l:i for i,l in enumerate(tags)}
    counts=np.zeros((m,m))
    init=np.zeros(m)
    freq=np.zeros(m)
    for s in y:
        init[lab[s[0]]]+=1
        for a,b in zip(s,s[1:]):counts[lab[a],lab[b]]+=1
        for a in s:freq[lab[a]]+=1
    p=(freq+.5)/(freq.sum()+.5*m)
    t=np.log((counts+p)/(counts.sum(1,keepdims=True)+1)/p)
    start=np.log((init+p)/(init.sum()+1)/p)
    legal=np.zeros((m,m))
    begin=np.zeros(m)
    for j,b in enumerate(tags):
        if b.startswith('I-'):
            begin[j]=-1e4
            for i,a in enumerate(tags):
                if a not in ('B-'+b[2:],b):legal[i,j]=-1e4
    return t,start,legal,begin
def decode(raw,x,tags,tr,scale,bias):
    t,start,legal,begin=tr
    trans=t*scale+legal
    initial=start*scale+begin
    raw=raw.copy()
    if 'O' in tags:raw[:,tags.index('O')]+=bias
    idx=0
    seq=[]
    for sent in x:
        scores=raw[idx]+initial
        history=[]
        for j in range(idx+1,idx+len(sent)):
            mat=scores[:,None]+trans
            history.append(mat.argmax(0))
            scores=mat.max(0)+raw[j]
        u=int(scores.argmax())
        out=[tags[u]]
        for back in history[::-1]:
            u=back[u]
            out.append(tags[u])
        seq.append(out[::-1])
        idx+=len(sent)
    return seq
def learn(x,y):
    tags=sorted({a for seq in y for a in seq})
    idx={a:i for i,a in enumerate(tags)}
    v=CountVectorizer(analyzer=identity,binary=True,min_df=2,dtype=np.float32)
    A=normalize(v.fit_transform(data(x)))
    Y=np.eye(len(tags),dtype='f')[[idx[t] for s in y for t in s]]
    prior=Y.mean(0)
    W=np.column_stack([lsqr(A,b,damp=.72,atol=.0002,btol=.0002,iter_lim=30)[0] for b in (Y-prior).T]).astype('f')
    tr=transitions(y,tags)
    def pred(z):return normalize(v.transform(data(z)))@W+prior,tags,tr
    return pred
def choose(d,raw,x,y,tags,tr,scales,biases):
    options=[]
    for scale in scales:
        for bias in biases if 'O' in tags else [0.]:
            out=decode(raw,x,tags,tr,scale,bias)
            score=metrics('sequence_labeling',d,y,out)[PRIMARY[d]]
            options.append((score,scale,bias))
    best=max(options,key=lambda r:r[0])
    report('inner primary,transition,background',best)
    return best[1:]
def fit(d,x,y):
    i,j=partition(x,d,1000)
    a,b=take(x,j),take(y,j)
    raw,tags,tr=learn(take(x,i),take(y,i))(a)
    pars=choose(d,raw,a,b,tags,tr,[.0,.025,.06,.11],[0.,-.15,-.3,-.45,-.6])
    model=learn(x,y)
    def pred(z):
        raw,tags,tr=model(z)
        return decode(raw,z,tags,tr,*pars)
    return pred

if __name__=='__main__': run('sequence_labeling',2,fit,METHOD)
