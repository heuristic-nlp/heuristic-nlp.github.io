import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def fit(train,name):
    src,tgt=zip(*train)
    vec=TfidfVectorizer(dtype=np.float32,sublinear_tf=True,token_pattern=r"(?u)\b\w+\b")
    matrix=vec.fit_transform(src).T.tocsr()
    def predict(docs):
        for i in range(0,len(docs),24):
            sim=vec.transform(docs[i:i+24])@matrix
            for j in range(sim.shape[0]):
                l,r=sim.indptr[j:j+2]
                k=sim.indices[l+sim.data[l:r].argmax()] if r>l else 0
                yield tgt[k]
    return predict

METHOD="Retrieve the training translation by source-side unigram TF-IDF cosine"

if __name__=="__main__": execute(__file__,METHOD,fit)

