import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import math
import re
from collections import Counter
from functools import lru_cache

@lru_cache(maxsize=10000)
def words(s):
    return frozenset(re.findall(r"\w+",s.lower()))

@lru_cache(maxsize=2000)
def sentences(s):
    return [v.strip() for v in re.split(r"(?<=[.!?])\s+|\n+",s) if v.strip()] or [s]

def fit(train,name):
    df=Counter()
    contexts=set(c for (q,c),y in train)
    for c in contexts: df.update(words(c))
    idf={w:math.log1p(len(contexts)/(n+1)) for w,n in df.items()}
    def predict(docs):
        for q,c in docs:
            qw=words(q)
            def score(s):
                sw=words(s)
                return sum(idf.get(w,0) for w in sorted(qw&sw))/math.sqrt(max(1,len(sw)))
            yield max(sentences(c),key=score)
    return predict

METHOD="Extract the sentence with the highest IDF-weighted question overlap"

if __name__=="__main__": execute(__file__,METHOD,fit)

