import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
from collections import Counter, defaultdict

def fit(train,name):
    word,suffix=defaultdict(Counter),defaultdict(Counter)
    prior=Counter()
    for sent,tags in train:
        for w,t in zip(sent,tags):
            k=w.lower()
            word[k][t]+=1
            suffix[k[-3:]][t]+=1
            prior[t]+=1
    word={k:c.most_common(1)[0][0] for k,c in word.items()}
    suffix={k:c.most_common(1)[0][0] for k,c in suffix.items()}
    default=prior.most_common(1)[0][0]
    return lambda docs: [[word.get(w.lower(),suffix.get(w.lower()[-3:],default)) for w in s] for s in docs]

METHOD="Lexical majority tag with three-character suffix backoff"

if __name__=="__main__": execute(__file__,METHOD,fit)

