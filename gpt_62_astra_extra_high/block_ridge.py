import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

class BlockRidge:
    """Average primal coefficients from independent exact dual ridge solves."""
    def __init__(self,rows,analyzer,block):
        docs,labels=zip(*rows); y=np.asarray(labels); self.cls=np.unique(y)
        self.vec=CountVectorizer(analyzer=analyzer,binary=True,min_df=2,dtype=np.float32)
        x=self.vec.fit_transform(docs).tocsr()
        nclass=len(self.cls)
        counts=np.stack([np.asarray(x[y==k].sum(axis=0)).ravel() for k in self.cls]).astype(np.float64)
        n=np.array([(y==k).sum() for k in self.cls])[:,None]
        odds=np.log((counts+1)/(n+2))-np.log((counts.sum(0)-counts+1)/(len(y)-n+2))
        self.bayes=odds.T.astype(np.float32)
        self.weight=(.3+np.max(abs(odds),axis=0)).astype(np.float32)
        z=normalize(x.multiply(self.weight).tocsr(),copy=False)
        coef=np.zeros((x.shape[1],nclass),dtype=np.float32)
        freq=n.ravel()/len(y)
        order=np.random.default_rng(924).permutation(len(y))
        groups=np.array_split(order,max(1,round(len(y)/block)))
        for idx in groups:
            m=z[idx]
            gram=(m@m.T).toarray()
            gram.flat[::len(idx)+1]+=.6
            targets=((y[idx,None]==self.cls[None,:])-freq).astype(np.float32)
            alpha=cho_solve(cho_factor(gram,overwrite_a=True,check_finite=False),targets,check_finite=False)
            coef+=m.T@alpha
        self.coef=coef/len(groups)
        self.center=freq.astype(np.float32)
        # Scales come from training inputs only and balance two independent scoring rules.
        ref=order[:min(2500,len(y))]
        nb=normalize(x[ref],copy=True)@self.bayes
        rr=z[ref]@self.coef
        self.scales=[max(1e-5,float(np.std(a-a.mean(1,keepdims=True)))) for a in (nb,rr)]

    def scores(self,docs):
        x=self.vec.transform(docs)
        nb=normalize(x,copy=True)@self.bayes/self.scales[0]
        rr=normalize(x.multiply(self.weight).tocsr(),copy=False)@self.coef/self.scales[1]
        return nb,rr

    def choose(self,dev):
        x,y=zip(*dev); a,b=self.scores(x)
        grid=[0.,.25,.5,.75,1.]
        quality=[float(np.mean(self.cls[((1-v)*a+v*b).argmax(axis=1)]==y)) for v in grid]
        return grid[int(np.argmax(quality))],dict(zip(map(str,grid),quality))

    def predict(self,docs,mix):
        for i in range(0,len(docs),1000):
            a,b=self.scores(docs[i:i+1000])
            yield from self.cls[((1-mix)*a+mix*b).argmax(axis=1)]

