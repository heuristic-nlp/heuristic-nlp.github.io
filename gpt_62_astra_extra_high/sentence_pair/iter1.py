import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

def design(pairs):
    out=[]
    for a,b in pairs:
        x,y=[set(re.findall(r"\w+",s.lower())) for s in (a,b)]
        n=len(x&y)
        out.append((1,n/max(1,len(x|y)),n/max(1,len(x)),n/max(1,len(y)),min(len(x),len(y))/max(1,len(x),len(y))))
    return np.asarray(out)

def fit(train,name):
    pairs,y=zip(*train)
    if name=="snli":
        vector=CountVectorizer()
        model=MultinomialNB().fit(vector.fit_transform(b for a,b in pairs),y)
        return lambda docs: model.predict(vector.transform(b for a,b in docs))
    coef=np.linalg.lstsq(design(pairs),y,rcond=None)[0]
    if name=="stsb": return lambda docs: np.clip(design(docs)@coef,0,5)
    return lambda docs: (design(docs)@coef>=0.5).astype(int)

METHOD="Hypothesis unigram Bayes for inference; least squares on directional word overlap for similarity"

if __name__=="__main__": execute(__file__,METHOD,fit)

