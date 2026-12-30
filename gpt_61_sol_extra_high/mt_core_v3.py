import math,difflib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from mt_core_v2 import PhraseMT,TOKEN,detok
class AdvancedPhraseMT(PhraseMT):
 def __init__(self):super().__init__(rounds=6,max_phrase=5,beam=7)
 def fit(self,pairs):
  super().fit(pairs);self.sources=[s for s,t in pairs];self.targets=[t for s,t in pairs];self.retrieval=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.3,max_features=220000,sublinear_tf=True,dtype=np.float32);self.rx=self.retrieval.fit_transform(self.sources);self.fit_info['retrieval_features']=self.rx.shape[1];self.fit_info['lm_order']=3;return self
 def nearest(self,queries):
  answers=[];confidence=[]
  for a in range(0,len(queries),48):
   q=queries[a:a+48];z=(self.retrieval.transform(q)@self.rx.T).tocsr()
   for i,source in enumerate(q):
    start,end=z.indptr[i:i+2];ix=z.indices[start:end];value=z.data[start:end]
    if not len(value):answers.append('');confidence.append(0.);continue
    take=np.argsort(value)[-3:];best=(-1.,int(ix[take[-1]]))
    for k in take:
     j=int(ix[k]);edit=difflib.SequenceMatcher(None,source.lower(),self.sources[j].lower(),autojunk=False).ratio();conf=float(value[k])*(.5+.5*edit)
     if conf>best[0]:best=(conf,j)
    answers.append(self.targets[best[1]]);confidence.append(best[0])
  return answers,np.array(confidence)
 def translate(self,source,lmweight=.15,trigram=True,swap_cost=None):
  if source in self.memory:return self.memory[source]
  raw=TOKEN.findall(source);words=[w.lower() for w in raw];ids=[self.sv.get(w,-1) for w in words];n=len(words);beam=self.beam;stacks=[[] for _ in range(n+1)];stacks[0]=[(0.,(),('<s>','<s>'))]
  cache={}
  def options(i,length):
   key=(i,length)
   if key in cache:return cache[key]
   opts=self.phrases.get(tuple(ids[i:i+length]));out=[]
   if opts:out=[(val,lp+.12*math.log1p(cnt)) for val,lp,cnt in opts[:3]]
   elif length==1:out=[((w,),lp) for w,lp in self.lex.get(words[i],[(raw[i],-5.)])[:2]]
   cache[key]=out;return out
  for i in range(n):
   states=sorted(stacks[i],key=lambda z:z[0],reverse=True)[:beam]
   if not states:continue
   opts=[]
   for length in range(1,min(self.max_phrase,n-i)+1):
    for phrase,lp in options(i,length):opts.append((length,phrase,lp))
   if swap_cost is not None:
    for l1,l2 in [(1,1),(1,2),(2,1)]:
     length=l1+l2
     if i+length>n or not all(w.isalnum() for w in words[i:i+length]):continue
     left=options(i,l1);right=options(i+l1,l2)
     if left and right:opts.append((length,right[0][0]+left[0][0],left[0][1]+right[0][1]-swap_cost*(length-1)))
   for score,out,hist in states:
    for length,phrase,lp in opts:
     lm,nh=self.lm(phrase,hist,True);stacks[i+length].append((score+lp+lmweight*lm+.08*len(phrase),out+phrase,nh))
   for j in range(i+1,min(n,i+self.max_phrase)+1):
    if len(stacks[j])>beam*12:stacks[j]=sorted(stacks[j],key=lambda z:z[0],reverse=True)[:beam*3]
  if not stacks[n]:return source
  best=max(stacks[n],key=lambda z:z[0]+lmweight*self.lm(('</s>',),z[2],True)[0]);return detok(best[1])
