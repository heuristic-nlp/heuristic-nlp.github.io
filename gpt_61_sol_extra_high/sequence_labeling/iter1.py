import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import defaultdict,Counter
from seqeval.metrics import f1_score

def shape(w):
 return ('D' if any(c.isdigit() for c in w) else 'U' if w.isupper() else 'T' if w[:1].isupper() else 'L')+'|'+w.lower()[-3:]
class Tagger:
 def fit(self,rows,field,names):
  self.names=names; self.k=len(names); self.idx={s:i for i,s in enumerate(names)}
  self.words=defaultdict(lambda:np.zeros(self.k)); self.sigs=defaultdict(lambda:np.zeros(self.k)); self.prior=np.ones(self.k)
  tr=np.ones((self.k,self.k))*.1; st=np.ones(self.k)*.1
  for r in rows:
   y=[self.idx[v] if isinstance(v,str) else v for v in r[field]]
   if not y:continue
   st[y[0]]+=1
   for j,(w,c) in enumerate(zip(r['tokens'],y)):
    self.words[w.lower()][c]+=1; self.sigs[shape(w)][c]+=1; self.prior[c]+=1
    if j:tr[y[j-1],c]+=1
  self.prior/=self.prior.sum(); self.tr=np.log(tr/tr.sum(axis=1,keepdims=True)); self.st=np.log(st/st.sum())
  return self
 def predict(self,words,weight=.35):
  em=[]
  for w in words:
   b=self.sigs.get(shape(w),self.prior); b=(b+2*self.prior)/(b.sum()+2)
   c=self.words.get(w.lower())
   p=b if c is None else (c+.1*b)/(c.sum()+.1)
   em.append(np.log(p+1e-12))
  if not em:return []
  scores=np.asarray(em); back=[]; v=scores[0]+weight*self.st
  for s in scores[1:]:
   z=v[:,None]+weight*self.tr; back.append(z.argmax(axis=0)); v=z.max(axis=0)+s
  y=[int(v.argmax())]
  for b in back[::-1]:y.append(int(b[y[-1]]))
  return [self.names[i] for i in y[::-1]]
def run(name):
 t=time.time(); rows=read_data('sequence_labeling',name,'train'); field='upos' if name=='ud_ewt_pos' else 'ner_tags'
 names=sorted({s for r in rows for s in r[field]}) if field=='upos' else metadata('sequence_labeling',name)['label_schemas'][field]['names']
 a,b=internal_split(len(rows)); m=Tagger().fit([rows[i] for i in a],field,names); gold=[[names[v] if isinstance(v,int) else v for v in rows[i][field]] for i in b]
 scores=[]
 for w in [0.,.15,.35,.7]:
  p=[m.predict(rows[i]['tokens'],w) for i in b]
  score=np.mean([u==v for yy,zz in zip(gold,p) for u,v in zip(yy,zz)]) if field=='upos' else f1_score(gold,p,zero_division=0)
  scores.append(float(score))
 weight=[0.,.15,.35,.7][int(np.argmax(scores))]; m=Tagger().fit(rows,field,names)
 ev=read_data('sequence_labeling',name,'test'); pred=[m.predict(r['tokens'],weight) for r in ev]
 gold=[[names[v] if isinstance(v,int) else v for v in r[field]] for r in ev]
 metrics={'token_accuracy':100*np.mean([u==v for yy,zz in zip(gold,pred) for u,v in zip(yy,zz)])}
 if field!='upos':metrics['entity_f1']=100*f1_score(gold,pred,zero_division=0)
 result('sequence_labeling',name,1,'Count-smoothed lexical/suffix HMM with Viterbi; transition selected on internal training holdout',len(rows),len(ev),metrics,t,{'internal_validation':{'transition_grid':[0.,.15,.35,.7],'scores':scores,'chosen':weight,'seed':42}})
if __name__=='__main__':run(sys.argv[1])
