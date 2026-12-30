import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

def log_odds(x,y):
    classes=np.unique(y)
    hits=np.asarray(np.stack([np.asarray(x[y==v].sum(axis=0)).ravel() for v in classes]),dtype=np.float64)
    n=np.array([(y==v).sum() for v in classes])
    pos=(hits+1)/(n[:,None]+2)
    neg=(hits.sum(0)-hits+1)/(len(y)-n[:,None]+2)
    return classes,np.log(pos/neg).T

def fit(train,name):
    x,y=zip(*train)
    vec=CountVectorizer(binary=True,ngram_range=(1,2),min_df=2,token_pattern=r"(?u)\b\w+\b|[!?]")
    mat=vec.fit_transform(x)
    cls,coef=log_odds(mat,np.asarray(y))
    return lambda docs: cls[(vec.transform(docs)@coef).argmax(axis=1)]

METHOD="Document-presence log odds with lexical unigrams and bigrams"

if __name__=="__main__": execute(__file__,METHOD,fit)

