import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sentence_pair.iter2 import tok,lexical,weight,rich,sn_feat,stem,forest,SequenceMatcher,sim,grams
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor,RandomForestRegressor,RandomForestClassifier
from scipy.sparse.linalg import lsqr
from scipy.linalg import solve
from functools import lru_cache
def METHOD(d):
    if d=='snli':return 'Supervised lexical difference and replacement least squares, stacked on disjoint premises with lexical probability trees'
    return 'Bidirectional IDF soft token alignment and normalized pair feature kernels combined with bagged similarity trees'
def templates(pair):
    a,b=map(tok,pair)
    A,B=set(a),set(b)
    for w in b:yield 'hyp='+w
    for w in B-A:yield 'new='+w
    for w in A-B:yield 'lost='+w
    for w in A&B:yield 'kept='+w
    for t,u in zip(b,b[1:]):
        yield 'big='+t+' '+u
        yield 'ov='+t+str(u in A)
    if b:
        yield 'first='+b[0]
        yield 'last='+b[-1]
    codes=''.join('1' if t in A else '0' for t in b)
    yield 'all='+codes
    for i in range(len(b)):
        yield 'ctx='+codes[max(0,i-1):i+2]+' '+b[i]
    for l,r in zip(a,b):
        if l!=r:yield 'sub='+l+'>'+r
    for i in range(1,len(a)):
        if a[i-1] in B and a[i] not in B:
            yield 'gap='+a[i-1]
def linear(x,y):
    v=CountVectorizer(analyzer=templates,min_df=6,binary=True,dtype=np.float32)
    m=normalize(v.fit_transform(x))
    Y=np.eye(3,dtype='f')[y]
    avg=Y.mean(0)
    W=np.column_stack([lsqr(m,t,damp=1.,atol=1e-4,btol=1e-4,iter_lim=36)[0] for t in (Y-avg).T]).astype('f')
    return lambda z:normalize(v.transform(z))@W+avg
def inference(x,y):
    i,j=partition(x,'snli',80000)
    a,b=take(x,i),take(y,i)
    prob=linear(a,b)
    L=lexical(a,b)
    D=weight(a)
    def stack(z):
        p=prob(z)
        features=np.asarray([sn_feat(pair,D,L) for pair in z],dtype='f')
        return np.hstack([features,p]),p
    hold,g=take(x,j),np.asarray(take(y,j))
    X,p=stack(hold)
    k,l=partition(hold,'snli',4000)
    model=forest('snli',X[k],g[k])
    tree=model.predict_proba(X[l])
    weights=(0.,.2,.4,.6,.8,1.)
    acc=[np.mean(((1-t)*tree+t*p[l]).argmax(1)==g[l]) for t in weights]
    t=weights[np.argmax(acc)]
    report('inner accuracy, linear share',acc,t)
    model=forest('snli',X,g)
    def pred(z):
        features,p=stack(z)
        return ((1-t)*model.predict_proba(features)+t*p).argmax(1)
    return pred
@lru_cache(maxsize=180000)
def fuzzy(w,v):
    if w==v:return 1.
    if stem(w)==stem(v):return .92
    if min(len(w),len(v))<3:return 0.
    m=SequenceMatcher(None,w,v,autojunk=False)
    return max(0.,2*m.ratio()-1.)
def extra(pair,idf):
    a,b=map(tok,pair)
    out=rich(pair,idf)
    for left,right in ((a,b),(b,a)):
        scores=[]
        weights=[]
        positions=[]
        for i,w in enumerate(left):
            u,k=max(((fuzzy(w,t),-abs(i/max(1,len(left))-j/max(1,len(right)))) for j,t in enumerate(right)),default=(0,0))
            scores.append(u)
            weights.append(idf.get(w,7.))
            positions.append(k*u)
        W=sum(weights)+.001
        out.extend([sum(w*s**p for s,w in zip(scores,weights))/W for p in (1,2,4)])
        out.extend([min(scores,default=0.),sum(positions)/(len(left)+.001),sum(1-s for s in scores),sum(s==0 for s in scores)])
        out.extend(sorted([w*(1-s) for w,s in zip(weights,scores)]+[0.,0.,0.],reverse=True)[:3])
    for size in (1,2,3):
        u,v=(grams(tuple(t),size) for t in (a,b))
        out.extend(sim(u,v))
        total=sum((u&v).values())
        out.append(total/math.sqrt(max(1,len(a)*len(b))))
    def cos(x,y):
        same=sum(x[w]*y[w] for w in x if w in y)
        return same/(math.sqrt(sum(s*s for s in x.values())*sum(s*s for s in y.values()))+.001)
    for p in (0.,.5,1.,1.5):
        u,v=({w:n*idf.get(w,7.)**p for w,n in Counter(t).items()} for t in (a,b))
        out.append(cos(u,v))
    return out
def pairmodel(d,x,y):
    D=weight(x)
    X=np.asarray([extra(pair,D) for pair in x],dtype='f')
    scaler=StandardScaler().fit(X)
    A=np.clip(scaler.transform(X),-3,3).astype('d')/math.sqrt(X.shape[1])
    # explicit quadratic kernel and Cholesky solve
    K=A@A.T
    K+=1.
    K*=K
    K.flat[::len(x)+1]+=.95
    coeff=solve(K,np.array(y,dtype='d')-np.mean(y),assume_a='pos')
    reg=d=='stsb'
    C=RandomForestRegressor if reg else RandomForestClassifier
    tree=C(n_estimators=100,min_samples_leaf=3,max_features=.38,random_state=627,n_jobs=1).fit(X,y)
    alt=forest(d,X,y)
    def pred(z):
        B=np.asarray([extra(pair,D) for pair in z],dtype='f')
        norm=np.clip(scaler.transform(B),-3,3).astype('d')/math.sqrt(X.shape[1])
        kernel=(1+norm@A.T)**2@coeff+np.mean(y)
        def output(model):
            return model.predict(B) if reg else model.predict_proba(B)[:,1]
        return output(alt),output(tree),kernel
    return pred
def fit(d,x,y):
    if d=='snli':return inference(x,y)
    i,j=partition(x,d,800)
    P=pairmodel(d,take(x,i),take(y,i))(take(x,j))
    g=take(y,j)
    opts=[(s,t,4-s-t,h) for s in range(5) for t in range(5-s) for h in ([.4,.45,.5,.55,.6] if d=='mrpc' else [0.])]
    def blend(P,w):
        a,b,c,h=w
        p=(a*P[0]+b*P[1]+c*P[2])/4.
        return np.clip(p,0.,5.) if d=='stsb' else (p>=h).astype('i')
    def objective(w):return metrics('sentence_pair',d,g,blend(P,w))[PRIMARY[d]]
    best=max(opts,key=objective)
    report('inner primary and weights',objective(best),best)
    model=pairmodel(d,x,y)
    return lambda z:blend(model(z),best)

if __name__=='__main__': run('sentence_pair',3,fit,METHOD)
