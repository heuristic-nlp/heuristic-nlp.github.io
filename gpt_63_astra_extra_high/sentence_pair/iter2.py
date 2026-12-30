import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sentence_pair.iter1 import tok,features,ExtraTreesClassifier,ExtraTreesRegressor
from difflib import SequenceMatcher
from sklearn.model_selection import train_test_split
def METHOD(d):
    return 'Directional overlap, ranked differences and training-split hypothesis likelihood trees' if d=='snli' else 'IDF alignment, substring and order similarities with extra trees'
def weighted(df):
    n=df.pop(None)
    return {w:math.log((n+1)/(v+1))+.2 for w,v in df.items()}
def weight(x):
    df=Counter()
    for pair in x:
        for t in pair:df.update(set(tok(t)))
    df[None]=len(x)*2
    return weighted(df)
def match(a,b,w):
    A,B=set(a),set(b)
    common=A&B
    s=sum(w.get(t,7) for t in sorted(common))
    l=[w.get(t,7) for t in sorted(A-B)]
    r=[w.get(t,7) for t in sorted(B-A)]
    aa,bb=sum(l)+s,sum(r)+s
    return [s/(aa+1e-8),s/(bb+1e-8),2*s/(aa+bb+1e-8),s,aa,bb,max(l,default=0),max(r,default=0),sum(l),sum(r),min(l,default=0),min(r,default=0),abs(aa-bb)]
def grams(s,k):return Counter(s[i:i+k] for i in range(len(s)-k+1))
def sim(a,b):
    n=sum((a&b).values())
    m=sum(a.values())
    l=sum(b.values())
    return [n/max(1,m),n/max(1,l),2*n/max(1,m+l),n/max(1,m+l-n),abs(m-l)/max(1,m+l)]
def stem(w):
    for k in (3,2,1):
        if len(w)>=k+3 and w[-k:] in ('ing','ies','es','ed','ly','s'):return w[:-k]
    return w
def rich(pair,idf):
    a,b=map(tok,pair)
    f=features(pair)+match(a,b,idf)
    for x,y in [(a,b),([stem(t) for t in a],[stem(t) for t in b])]:
        f+=sim(Counter(x),Counter(y))+sim(grams(tuple(x),2),grams(tuple(y),2))
        seq=SequenceMatcher(None,x,y,autojunk=False)
        f+=[seq.ratio(),seq.find_longest_match().size/max(1,len(x),len(y))]
    x,y=' '.join(a),' '.join(b)
    for k in (2,3,4,5):f+=sim(grams(x,k),grams(y,k))
    f.append(SequenceMatcher(None,x,y,autojunk=False).ratio())
    for regex in [r'\b[A-Z]\w*',r'\d+(?:[.,]\d+)*',r'[^\w\s]']:
        u,v=[Counter(t.lower() for t in re.findall(regex,s)) for s in pair]
        f+=sim(u,v)+[int(u==v),len(u),len(v)]
    return f
def cues(a,b):
    A=set(a)
    B=set(b)
    for t in B:yield 'h'+t
    for t in B-A:yield 'u'+t
    for t in A-B:yield 'd'+t
    for u,v in zip(b,b[1:]):yield 'g'+u+' '+v
def lexical(x,y):
    counter=defaultdict(lambda:[0,0,0])
    for (s,t),l in zip(x,y):
        a,b=tok(s),tok(t)
        for f in cues(a,b):counter[f][l]+=1
    weights={}
    for k,c in counter.items():
        n=sum(c)
        if n>=5:weights[k]=tuple(math.log((u+3)*3/(n+9)) for u in c)
    return weights
def sn_feat(pair,idf,L):
    a,b=map(tok,pair)
    f=features(pair)+match(a,b,idf)
    z={'h':[],'u':[],'d':[],'g':[]}
    for k in sorted(cues(a,b)):
        if k in L:z[k[0]].append(L[k])
    for v in z.values():
        for u in zip(*v) if v else [(0.,)]*3:f.extend((sum(u),max(u),min(u)))
    return f
def forest(d,X,y):
    reg=d=='stsb'
    alg=ExtraTreesRegressor if reg else ExtraTreesClassifier
    return alg(n_estimators=120 if d!='snli' else 72,min_samples_leaf=3 if d!='snli' else 7,max_features=.55 if d!='snli' else 'sqrt',random_state=19,n_jobs=1).fit(np.asarray(X,dtype='f'),y)
def learn(d,x,y):
    if d=='snli':
        i,j=partition(x,d,65000)
        L=lexical(take(x,i),take(y,i))
        idf=weight(take(x,i))
        fx=lambda p:sn_feat(p,idf,L)
        X=[fx(x[t]) for t in j]
        model=forest(d,X,take(y,j))
    else:
        idf=weight(x)
        fx=lambda p:rich(p,idf)
        model=forest(d,[fx(p) for p in x],y)
    return lambda z:model.predict([fx(p) for p in z])
def fit(d,x,y):
    if d!='snli':
        i,j=partition(x,d)
        val=learn(d,take(x,i),take(y,i))(take(x,j))
        report('inner',metrics('sentence_pair',d,take(y,j),val))
    return learn(d,x,y)

if __name__=='__main__': run('sentence_pair',2,fit,METHOD)
