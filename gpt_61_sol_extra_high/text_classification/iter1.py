import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

def run(name):
 t=time.time(); rows=read_data('text_classification',name,'train'); field='sentence' if name=='sst2' else 'text'
 v=CountVectorizer(min_df=2,max_features=180000,dtype=np.float64)
 x=v.fit_transform([r[field] for r in rows]); y=np.array([r['label'] for r in rows])
 model=MultinomialNB(alpha=1.).fit(x,y)
 ev=read_data('text_classification',name,EVAL.get(name,'test'))
 pred=model.predict(v.transform([r[field] for r in ev]))
 result('text_classification',name,1,'Training-only unigram multinomial Naive Bayes',len(rows),len(ev),{'accuracy':100*accuracy_score([r['label'] for r in ev],pred)},t,{'parameters':{'alpha':1.,'max_features':180000,'min_df':2}})
if __name__=='__main__':run(sys.argv[1])
