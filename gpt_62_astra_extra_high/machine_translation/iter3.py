import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import numpy as np
import sacrebleu
from iter2 import Translator
from sklearn.feature_extraction.text import TfidfVectorizer
from development import development_rows,record

class Memory:
    def __init__(self,rows):
        x,self.y=zip(*rows)
        self.v=TfidfVectorizer(ngram_range=(1,2),dtype=np.float32,min_df=1,sublinear_tf=True,token_pattern=r"(?u)\b\w+\b")
        self.m=self.v.fit_transform(x).T.tocsr()
    def search(self,docs):
        out=[]
        for i in range(0,len(docs),16):
            sim=self.v.transform(docs[i:i+16])@self.m
            for j in range(sim.shape[0]):
                l,r=sim.indptr[j:j+2]
                if r==l:out.append((0.,""));continue
                p=l+sim.data[l:r].argmax()
                out.append((float(sim.data[p]),self.y[sim.indices[p]]))
        return out

def fit(train,name):
    sub,dev=development_rows(train,"machine_translation",450)
    trial=Translator(sub); retr=Memory(sub)
    src,gold=zip(*dev); mem=retr.search(src)
    trials=[]
    for weight in (0.,.15,.38,.70):
        raw=[trial.translate(s,weight) for s in src]
        for cutoff in (.70,.84,.96,1.1):
            out=[t if sim>=cutoff else p for (sim,t),p in zip(mem,raw)]
            score=sacrebleu.corpus_bleu(out,[gold]).score
            trials.append((score,weight,cutoff))
    trial.close()
    best,weight,cutoff=max(trials,key=lambda v:v[0])
    record(3,"machine_translation",name,dict(dev_n=len(dev),selection="corpus BLEU",candidates=trials,weight=weight,cutoff=cutoff))
    del trial,retr
    model=Translator(train); retr=Memory(train)
    def predict(docs):
        try:
            for s,(v,t) in zip(docs,retr.search(docs)):
                yield t if v>=cutoff else model.translate(s,weight)
        finally:model.close()
    return predict

METHOD="Phrase beam search with a target bigram LM and a high-similarity translation memory, selected by train-held-out corpus BLEU"

if __name__=="__main__": execute(__file__,METHOD,fit)

