import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from extractive_qa.iter2 import idfs,priors,parse,boundaries,rows,sample,tune,ExtraTreesClassifier
from sklearn.ensemble import ExtraTreesRegressor
def METHOD(d):
    m='Four-sentence retrieval, start ranking and conditional end selection by expected token F1'
    return m+(' with a disjoint training-only abstention regressor' if d=='squad_v2' else '')
def info(pair,D,H):
    ctx=parse(pair,D,H,depth=4)
    p,M,W,t,C,F,prior,kind,spans,term,q=ctx
    current=set(t)
    total=sum(term[w] for w in sorted(term))+.01
    missing=[term[w] for w in sorted(term) if w not in current]
    nums={w for w in q if w.isdigit()}
    proper={w.lower() for w in re.findall(r'\b[A-Z]\w*',pair[0])[1:]}
    high=sorted((term[w] for w in sorted(term) if w in current),reverse=True)
    first,second=[s[0] for s in spans[:2]]+[0.]*(2-min(2,len(spans)))
    global_features=[len(q),len(W),len(term),len(missing),max(missing,default=0.),sum(missing)/total,len(nums),len(nums-current),len(proper),len(proper-current),sum(high)/total,first,first-second,len(spans)]+kind
    adj=set(zip(q,q[1:]))
    matches=[int((u,v) in adj) for u,v in zip(t,t[1:])]+[0]
    indicators=[int(w in proper) for w in t]
    return ctx,global_features,matches,indicators
def richer(doc,i,l,h,V,D):
    ctx,G,B,A=doc
    p,M,W,t,C,F,prior,kind,spans,term,q=ctx
    L=max(l,i-8)
    R=min(i+9,h)
    return V+[G[5],G[9],G[12],sum(B[l:h]),sum(B[L:i]),sum(B[i:R]),sum(F[L:i]),sum(F[i+1:R]),sum(A[l:h]),sum(A[L:i]),sum(A[i+1:R]),int(i>l and C[i]==C[i-1]),int(i+1<h and C[i]==C[i+1]),max(F[L:i],default=0.),max(F[i+1:R],default=0.)]+[D.get(t[j],6.) if l<=j<h else -1. for j in (i-2,i-1,i+1,i+2)]+[float(i>l and W[i-1] in ('(','"',':','“')),float(i+1<h and W[i+1] in (')','"',';',':','”')),int(C[i]==4 and len(t[i])==4)]
def endings(doc,i,l,h,D):
    ctx,G,B,A=doc
    p,M,W,t,C,F,prior,kind,spans,term,q=ctx
    for j in range(i,min(h,i+12)):
        if not C[j]:continue
        lo=max(l,j-2)
        hi=min(h,j+5)
        yield j,[j-i,h-j-1,C[i],C[j],int(C[j]==C[i]),F[i],F[j],max(F[i:j+1]),sum(F[i:j+1]),max(F[j+1:hi],default=0),sum(F[j+1:hi]),sum(B[j:hi]),sum(A[i:j+1]),D.get(t[i],6.),D.get(t[j],6.),len(t[j]),int(W[j].isdigit()),int(any(c==0 for c in C[i:j+1])),int(all(c in (2,3) for c in C[i:j+1])),int(j+1<h and W[j+1] in (',','.',':',';','?')),int(j+1<h and W[j+1] in (')','”','"')),int(j>i and W[j-1]=='-')]+[C[k] if l<=k<h else -1 for k in (j-1,j+1,j+2,j+3)]+[F[k] if l<=k<h else 0 for k in (j-1,j+1,j+2,j+3)]+[D.get(t[k],6.) if l<=k<h else -1 for k in (j+1,j+2)]+kind
def classify(X,Y,seed):
    m=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=6,max_depth=26,max_features=.38,n_jobs=1,random_state=seed)
    m.fit(np.asarray(X,dtype='f'),Y)
    return m
def train(x,y):
    D=idfs(x)
    H=priors(x,y)
    sx,sy,ex,ey=[],[],[],[]
    rng=random.Random(8801)
    for j in sample(x,y,26000):
        doc=info(x[j],D,H)
        start,end=boundaries(doc[0],y[j])
        cand=list(rows(doc[0],D))
        for i,l,h,v in cand:
            if i==start or rng.random()<12/max(1,len(cand)):
                sx.append(np.asarray(richer(doc,i,l,h,v,D),dtype='f'))
                sy.append(int(i==start))
            if i==start and i<=end<min(i+12,h):
                for u,w in endings(doc,i,l,h,D):
                    ex.append(np.asarray(w,dtype='f'))
                    ey.append(int(u==end))
    report('training starts/ends',len(sy),sum(sy),len(ey),sum(ey))
    start_model=classify(sx,sy,200)
    del sx,sy
    end_model=classify(ex,ey,201)
    del ex,ey
    def batch(z):
        docs=[]
        sx=[]
        for pair in z:
            doc=info(pair,D,H)
            arr=[]
            for i,l,h,v in rows(doc[0],D):
                arr.append((len(sx),i,l,h,v))
                sx.append(richer(doc,i,l,h,v,D))
            docs.append((doc,arr))
        start=start_model.predict_proba(np.asarray(sx,dtype='f'))[:,1] if sx else []
        ends=[]
        ex=[]
        for doc,arr in docs:
            ranked=sorted(arr,key=lambda r:-start[r[0]])[:5]
            options=[]
            for index,i,l,h,v in ranked:
                choices=list(endings(doc,i,l,h,D))
                options.append((start[index],i,v,[e for e,w in choices],len(ex)))
                ex.extend(w for e,w in choices)
            ends.append(options)
        end=end_model.predict_proba(np.asarray(ex,dtype='f'))[:,1] if ex else []
        for (doc,arr),opt in zip(docs,ends):
            ctx,G,B,A=doc
            p,M=ctx[:2]
            candidates=[]
            for prob,i,v,js,offset in opt:
                u=end[offset:offset+len(js)]
                dens=(u+.0001)/(1.001-u)
                dens=dens/dens.sum()
                for j,w in zip(js,dens):
                    candidates.append((i,j,float(prob*w),v,prob))
            if not candidates:
                yield '',G+[0.]*12,0.
                continue
            # Expected overlap of spans in the candidate distribution.
            a,b,mass=(np.array(t) for t in zip(*[c[:3] for c in candidates]))
            n=b-a+1
            common=np.maximum(0,np.minimum.outer(b,b)-np.maximum.outer(a,a)+1)
            utility=(2*common/np.add.outer(n,n))@mass
            idx=int(np.argmax(utility))
            i,j,pr,v,prob=candidates[idx]
            result=p[M[i].start():M[j].end()]
            second=opt[1][0] if len(opt)>1 else 0.
            extra=[opt[0][0],second,opt[0][0]-second,prob,pr,utility[idx],v[0],v[2],v[3],v[4],v[11],j-i]
            yield result,G+extra,float(utility[idx])
    def predict(z):
        return [r for i in range(0,len(z),96) for r in batch(z[i:i+96])]
    return predict
def fit(d,x,y):
    i,j=partition(x,d,2400)
    tx,ty=take(x,i),take(y,i)
    null=None
    if d=='squad_v2':
        a,b=partition(tx,d,8500)
        model=train(take(tx,a),take(ty,a))
        values=model(take(tx,b))
        X=np.asarray([r[1] for r in values],dtype='f')
        Y=[qa_item(d,g,s)[0]-qa_item(d,g,'')[0] for g,(s,v,t) in zip(take(ty,b),values)]
        null=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=12,max_features=.65,random_state=640,n_jobs=1).fit(X,Y)
    else:model=train(tx,ty)
    def conf(z):
        parts=model(z)
        scores=null.predict(np.asarray([r[1] for r in parts],dtype='f')) if null is not None else [r[2] for r in parts]
        return [(r[0],float(s)) for r,s in zip(parts,scores)]
    cutoff=tune(d,take(y,j),conf(take(x,j)))
    return lambda z:[s if p>=cutoff else '' for s,p in conf(z)]

if __name__=='__main__': run('extractive_qa',3,fit,METHOD)
