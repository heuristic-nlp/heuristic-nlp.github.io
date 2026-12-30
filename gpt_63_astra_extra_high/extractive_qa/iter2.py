import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from extractive_qa.iter1 import rx,shape,key,idfs
from sklearn.ensemble import ExtraTreesClassifier
def METHOD(d):return 'IDF sentence selection and supervised answer-start ranking with shape expansion'+(' and training-calibrated null cutoff' if d=='squad_v2' else '')
types=['p','w','T','U','D']
def qt(q):
    a=re.findall(r'\w+',q.lower())
    return next((t for t in a if t in {'when','who','which','where','why','what','whose','whom','how'}),'_')
def question(q):
    h=qt(q)
    return (key(q) if h=='how' else h)
def priors(x,y):
    hist=defaultdict(Counter)
    for (q,_),a in zip(x,y):
        if a['text']:
            t=rx.findall(a['text'][0])
            if t:
                hist[question(q)][shape(t[0])]+=1
                hist['*'][shape(t[0])]+=1
    return {k:[(c[h]+1)/(sum(c.values())+5) for h in types] for k,c in hist.items()}
def parse(pair,weights,hist,depth=2):
    q,p=pair
    matches=list(rx.finditer(p))
    words=[m.group() for m in matches]
    t=[w.lower() for w in words]
    cats=[types.index(shape(w)) for w in words]
    n=len(t)
    qtoks=[w.lower() for w in rx.findall(q) if w[0].isalnum()]
    qs=set(qtoks)
    term={w:weights.get(w,6.) for w in qs}
    flags=[term.get(w,0.) for w in t]
    total=sum(term[w] for w in sorted(term))+.01
    which=question(q)
    pri=hist.get(which,hist['*'])
    wkind=[int(which==u) for u in ('who','when','where','what','which','how many','why')]
    spans=[]
    lo=0
    for i,w in enumerate(words):
        if i==n-1 or (w in {'.','?','!'} and i-lo>2):
            xs=set(t[lo:i+1])&qs
            evidence=sum(term[z] for z in sorted(xs))
            length=i+1-lo
            spans.append((evidence/(30+length)**.24,lo,i+1,evidence/total,len(xs),length))
            lo=i+1
    spans.sort(key=lambda z:-z[0])
    return p,matches,words,t,cats,flags,pri,wkind,spans[:depth],term,qtoks
def rows(ctx,weights):
    p,M,W,t,cat,F,pr,kinds,spans,term,qtoks=ctx
    for rank,(s,l,h,share,count,L) in enumerate(spans):
        left=-1
        right=h
        prev={}
        for j in range(h-1,l-1,-1):
            prev[j]=right
            if F[j]:right=j
        for i in range(l,h):
            r=prev[i]
            if cat[i]:
                c=cat[i]
                a=i-left if left>=0 else 100
                b=r-i if r<h else 100
                neigh=[cat[j] if l<=j<h else -1 for j in (i-2,i-1,i+1,i+2)]
                local=[F[j] if l<=j<h else 0. for j in (i-2,i-1,i+1,i+2)]
                around=F[max(l,i-6):min(i+7,h)]
                vec=[rank,s,share,count,L,l/max(1,len(t)),i-l,h-i-1,(i-l)/L,c,pr[c],F[i],weights.get(t[i],6.),len(t[i]),int(W[i].isdigit()),int(W[i].istitle()),a,b,min(a,b),F[left] if a<100 else 0.,F[r] if b<100 else 0.,max(around),sum(around)-F[i],int(i>l and W[i-1]==','),int(i+1<h and W[i+1]==','),len(qtoks)]+neigh+local+kinds
                yield i,l,h,vec
            if F[i]:left=i
def boundaries(ctx,a):
    if not a['text']:return -1,-1
    start=a['answer_start'][0]
    end=start+len(a['text'][0])
    M=ctx[1]
    i=next((i for i,m in enumerate(M) if m.end()>start),-1)
    j=next((i for i,m in enumerate(M) if m.end()>=end),-1)
    return i,j
def expand(ctx,i,h):
    p,M,W,t,cat,F=ctx[:6]
    j=i
    if cat[i] in (2,3):
        while j+1<h and cat[j+1] in (2,3) and not F[j+1] and j-i<6:j+=1
    elif cat[i]==4 and j+1<h and W[j+1]=='%':j+=1
    elif cat[i]==1:
        while j+1<h and cat[j+1]==1 and not F[j+1] and j-i<2:j+=1
    return p[M[i].start():M[j].end()]
def sample(x,y,limit):
    valid=[i for i,a in enumerate(y) if a['text']]
    random.Random(440).shuffle(valid)
    return valid[:limit]
def learn(x,y):
    D=idfs(x)
    H=priors(x,y)
    rng=random.Random(310)
    X=[]
    Y=[]
    for j in sample(x,y,14500):
        ctx=parse(x[j],D,H)
        start,end=boundaries(ctx,y[j])
        candidates=list(rows(ctx,D))
        for i,l,h,v in candidates:
            if i==start or rng.random()<10/max(1,len(candidates)):
                X.append(v)
                Y.append(int(i==start))
    report('train start examples',len(X),sum(Y))
    model=ExtraTreesClassifier(n_estimators=40,min_samples_leaf=7,max_features=.42,max_depth=23,random_state=911,n_jobs=1)
    model.fit(np.asarray(X,dtype='f'),Y)
    def predict(z):
        out=[]
        for j in range(0,len(z),160):
            info=[]
            features=[]
            for pair in z[j:j+160]:
                ctx=parse(pair,D,H)
                cand=list(rows(ctx,D))
                info.append((ctx,cand,len(features)))
                features.extend(a[3] for a in cand)
            probs=model.predict_proba(np.asarray(features,dtype='f'))[:,1] if features else []
            for ctx,cand,k in info:
                if not cand:out.append(('',0.));continue
                a=int(np.argmax(probs[k:k+len(cand)]))
                i,l,h,v=cand[a]
                out.append((expand(ctx,i,h),float(probs[k+a])))
        return out
    return predict
def tune(d,gold,pairs):
    scores=np.array([qa_item(d,g,t)[0] for g,(t,p) in zip(gold,pairs)])
    if d!='squad_v2':
        report('inner F1',scores.mean()*100)
        return -1.
    null=np.array([qa_item(d,g,'')[0] for g in gold])
    conf=np.array([p for t,p in pairs])
    choices=np.r_[-np.inf,np.unique(conf),np.inf]
    def measure(th):return float(np.where(conf>=th,scores,null).mean())
    threshold=max(choices,key=measure)
    report('inner F1, null cutoff',100*measure(threshold),float(threshold))
    return threshold
def fit(d,x,y):
    i,j=partition(x,d,2100)
    model=learn(take(x,i),take(y,i))
    cutoff=tune(d,take(y,j),model(take(x,j)))
    return lambda z:[s if p>=cutoff else '' for s,p in model(z)]

if __name__=='__main__': run('extractive_qa',2,fit,METHOD)
