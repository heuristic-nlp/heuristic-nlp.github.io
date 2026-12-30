import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import re
from block_ridge import BlockRidge
from development import development_rows,record

def tokens(text):
    w=re.findall(r"\w+|[^\w\s]",text.lower().replace("<br />"," "))
    yield from w
    for i,t in enumerate(w):
        if i: yield "2="+w[i-1]+" "+t
        if i>1: yield "3="+w[i-2]+" "+w[i-1]+" "+t
        if len(t)>3:
            yield "s="+t[-3:];yield "p="+t[:4]

def fit(train,name):
    sub,dev=development_rows(train,"text_classification",2400)
    trial=BlockRidge(sub,tokens,1536)
    mix,scores=trial.choose(dev);del trial
    record(3,"text_classification",name,dict(dev_n=len(dev),ridge_mix=mix,dev_accuracy=scores))
    final=BlockRidge(train,tokens,1536)
    return lambda docs:final.predict(docs,mix)

METHOD="Subword and lexical trigram log odds blended with averaged exact Cholesky ridge solutions"

if __name__=="__main__": execute(__file__,METHOD,fit)

