import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sklearn.feature_extraction.text import CountVectorizer
def METHOD(d):return 'Binary unigram multinomial Bayes with additive smoothing'
def fit(d,x,y):
    vec=CountVectorizer(binary=True,token_pattern=r"(?u)\b\w+\b",dtype=np.float32)
    X=vec.fit_transform(x)
    lab,idx=np.unique(y,return_inverse=True)
    mat=X.T@np.eye(len(lab))[idx]+1
    w=np.log(mat/mat.sum(0))
    prior=np.log(np.bincount(idx)/len(y))
    return lambda z:lab[(vec.transform(z)@w+prior).argmax(1)]

if __name__=='__main__': run('text_classification',1,fit,METHOD)
