import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
def METHOD(d):return 'Extremely randomized trees over directional word, bigram and numeric overlap'
def tok(s):return re.findall(r'\w+',s.lower())
def scores(a,b):
    a,b=set(a),set(b)
    n=len(a&b)
    return [len(a),len(b),n,n/max(1,len(a)),n/max(1,len(b)),n/max(1,len(a|b)),len(b-a),len(a-b)]
def features(pair):
    a,b=map(tok,pair)
    return scores(a,b)+scores(zip(a,a[1:]),zip(b,b[1:]))+scores(filter(str.isdigit,a),filter(str.isdigit,b))+[int(a[:1]==b[:1]),int(a[-1:]==b[-1:])]
def fit(d,x,y):
    C=ExtraTreesRegressor if d=='stsb' else ExtraTreesClassifier
    model=C(n_estimators=64,max_depth=14,min_samples_leaf=5,random_state=71,n_jobs=1)
    model.fit(np.asarray([features(p) for p in x],np.float32),y)
    return lambda z:model.predict([features(p) for p in z])

if __name__=='__main__': run('sentence_pair',1,fit,METHOD)
