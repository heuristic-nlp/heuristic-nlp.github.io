import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse.linalg import lsqr
def METHOD(d):return 'Word uni/bigram TF-IDF and class log-ratio transformed regularized least squares, mixture selected on training holdout'
def ridge(a,Y,r):
    # Golub-Kahan bidiagonalization for damped linear least squares. No gradient training.
    avg=Y.mean(0)
    return np.column_stack([lsqr(a,b,damp=math.sqrt(r),atol=2e-5,btol=2e-5,iter_lim=45)[0] for b in (Y-avg).T]).astype('f'),avg
def word(x,y):
    v=TfidfVectorizer(ngram_range=(1,2),token_pattern=r"(?u)\b\w+\b|[!?]",min_df=2,sublinear_tf=True,dtype=np.float32)
    a=v.fit_transform(x)
    Y=np.eye(max(y)+1,dtype='f')[y]
    coef,avg=ridge(a,Y,1.)
    counts=a.copy()
    counts.data.fill(1)
    counts=counts.T@Y
    pos=counts+1
    neg=counts.sum(1,keepdims=True)-counts+1
    ratios=np.abs(np.log((pos/pos.sum(0))/(neg/neg.sum(0))))+.08
    n=1 if Y.shape[1]==2 else Y.shape[1]
    nb=[]
    for i in range(n):
        mat=normalize(a.multiply(ratios[:,i]))
        nb.append(ridge(mat,Y[:,i:i+1],1.)[0][:,0])
    def predict(z):
        X=v.transform(z)
        score=X@coef+avg
        alt=np.column_stack([normalize(X.multiply(ratios[:,i]))@w+avg[i] for i,w in enumerate(nb)])
        if n==1:alt=np.column_stack((alt[:,0],1-alt[:,0]))
        return [score,alt]
    return predict
def mix(pred,t):return (1-t)*pred[0]+t*pred[1]
def fit(d,x,y):
    i,j=partition(x,d,3500)
    val=word(take(x,i),take(y,i))(take(x,j))
    scores={a:accuracy_score(take(y,j),mix(val,a).argmax(1)) for a in (0.,.25,.5,.75,1.)}
    t=max(scores,key=scores.get)
    report('train_holdout mixing',scores,'selected',t)
    model=word(x,y)
    return lambda z:mix(model(z),t).argmax(1)

if __name__=='__main__': run('text_classification',2,fit,METHOD)
