import sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from linear_algebra import CountRatioRidge
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.metrics import accuracy_score

def make_holdout(texts,name):
 if name!='sst2':return internal_split(len(texts),.15)
 # A sentence-fragment corpus needs a containment-purged training holdout.
 words=[tuple(tok(s)) for s in texts];pool=np.array([i for i,w in enumerate(words) if len(w)>=12]);rng=np.random.RandomState(42);dev=rng.permutation(pool)[:1200];forbidden=set()
 for i in dev:
  w=words[i]
  for a in range(len(w)):
   for b in range(a+1,len(w)+1):forbidden.add(w[a:b])
 tr=np.array([i for i,w in enumerate(words) if w not in forbidden]);return tr,dev

def run(name):
 t=time.time();rows=read_data('text_classification',name,'train');field='sentence' if name=='sst2' else 'text';texts=[r[field] for r in rows];y=np.array([r['label'] for r in rows]);length=np.array([len(tok(s)) for s in texts]);a,b=make_holdout(texts,name)
 params=dict(ngram_range=(1,3),binary=True,min_df=2,max_features=400000,dtype=np.float64);configs=[];models=[]
 for minimum in ([0,4,8] if name=='sst2' else [0]):
  aa=a[length[a]>=minimum];v=CountVectorizer(**params);x=v.fit_transform(texts[i] for i in aa);z=v.transform(texts[i] for i in b)
  for alpha in ([.25,2.,16.] if name=='sst2' else [.25,2.]):
   m=CountRatioRidge().fit(x,y[aa],alpha);pred=m.decision_function(z);score=float(accuracy_score(y[b],m.classes[pred.argmax(1)]));configs.append((score,minimum,alpha));models.append(pred)
 bestidx=int(np.argmax([c[0] for c in configs]));best=configs[bestidx];worddev=models[bestidx];aa=a[length[a]>=best[1]];del x,z,m,models;gc.collect()
 cp=dict(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=180000,sublinear_tf=True,dtype=np.float64);cv=TfidfVectorizer(**cp);cx=cv.fit_transform(texts[i] for i in aa);cz=cv.transform(texts[i] for i in b);cs=[];cd=[]
 for alpha in [1.,8.]:
  cm=CountRatioRidge().fit(cx,y[aa],alpha,ratio=False);sc=cm.decision_function(cz);cs.append(float(accuracy_score(y[b],cm.classes[sc.argmax(1)])));cd.append(sc)
 ci=int(np.argmax(cs));chardev=cd[ci];blend_scores=[]
 for weight in [0.,.2,.4,.6,.8,1.]:
  score=worddev*(1-weight)+chardev*weight;blend_scores.append(float(accuracy_score(y[b],cm.classes[score.argmax(1)])))
 blend=[0.,.2,.4,.6,.8,1.][int(np.argmax(blend_scores))];del cx,cz,cm,cd;gc.collect();full=np.flatnonzero(length>=best[1]);v=CountVectorizer(**params);x=v.fit_transform(texts[i] for i in full);wm=CountRatioRidge().fit(x,y[full],best[2]);del x;gc.collect();cv=TfidfVectorizer(**cp);cx=cv.fit_transform(texts[i] for i in full);cm=CountRatioRidge().fit(cx,y[full],[1.,8.][ci],ratio=False);del cx;gc.collect()
 ev=read_data('text_classification',name,EVAL.get(name,'test'));et=[r[field] for r in ev];sc=(1-blend)*wm.decision_function(v.transform(et))+blend*cm.decision_function(cv.transform(et));p=wm.classes[sc.argmax(1)]
 result('text_classification',name,3,'Word-trigram and character TF-IDF ridge ensemble; containment-purged internal validation for sentence fragments',len(rows),len(ev),{'accuracy':100*accuracy_score([r['label'] for r in ev],p)},t,{'fitted_examples':len(full),'internal_validation':{'word_grid':[{'accuracy':100*s,'min_words':n,'alpha':al} for s,n,al in configs],'chosen_word':{'min_words':best[1],'alpha':best[2]},'char_alpha_grid':[1.,8.],'char_accuracy':cs,'chosen_char_alpha':[1.,8.][ci],'char_weight_grid':[0.,.2,.4,.6,.8,1.],'ensemble_accuracy':blend_scores,'chosen_char_weight':blend,'num_internal_train':len(a),'num_dev':len(b),'holdout':'containment-purged long training sentences' if name=='sst2' else 'random training rows','seed':42}})
if __name__=='__main__':run(sys.argv[1])
