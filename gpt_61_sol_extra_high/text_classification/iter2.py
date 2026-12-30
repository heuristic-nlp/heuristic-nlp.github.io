import sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from linear_algebra import CountRatioRidge
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score

def run(name):
 t=time.time();rows=read_data('text_classification',name,'train');field='sentence' if name=='sst2' else 'text';texts=[r[field] for r in rows];y=np.array([r['label'] for r in rows]);a,b=internal_split(len(rows),.15)
 params=dict(ngram_range=(1,2),binary=True,min_df=2,max_features=300000,dtype=np.float64)
 v=CountVectorizer(**params);x=v.fit_transform(texts[i] for i in a);z=v.transform(texts[i] for i in b)
 scores=[]
 for alpha in [.25,1.,4.]:
  m=CountRatioRidge().fit(x,y[a],alpha);scores.append(float(accuracy_score(y[b],m.predict(z))))
 alpha=[.25,1.,4.][int(np.argmax(scores))];del x,z,m;gc.collect()
 v=CountVectorizer(**params);x=v.fit_transform(texts);m=CountRatioRidge().fit(x,y,alpha)
 ev=read_data('text_classification',name,EVAL.get(name,'test'));p=m.predict(v.transform(r[field] for r in ev))
 result('text_classification',name,2,'Binary word/bigram class-count-ratio weighted ridge, solved by LSQR linear algebra',len(rows),len(ev),{'accuracy':100*accuracy_score([r['label'] for r in ev],p)},t,{'internal_validation':{'alpha_grid':[.25,1.,4.],'accuracy':scores,'chosen_alpha':alpha,'num_dev':len(b),'seed':42},'solver_diagnostics':[z[2] for z in m.models]})
if __name__=='__main__':run(sys.argv[1])
