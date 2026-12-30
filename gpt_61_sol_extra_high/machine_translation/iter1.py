import sys,time,math,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from collections import Counter,defaultdict
TOKEN=re.compile(r"\w+(?:['’]\w+)?|[^\w\s]",re.UNICODE)
def detok(words):
 s=' '.join(words);s=re.sub(r'\s+([.,!?;:%)\]}])',r'\1',s);s=re.sub(r'([(\[{])\s+',r'\1',s);s=re.sub(r"\b([A-Za-zÀ-ÿ])\s+['’]\s+",r"\1'",s)
 return s
class LexicalMT:
 def fit(self,pairs):
  self.count=defaultdict(Counter);self.tfreq=Counter();self.memory={}
  for source,target in pairs:
   ss=[w.lower() for w in TOKEN.findall(source)];tt=TOKEN.findall(target)
   self.tfreq.update(tt);self.memory.setdefault(source,target)
   if not ss or not tt:continue
   for i,w in enumerate(ss):
    center=(i+.5)*len(tt)/len(ss)-.5
    for j in range(max(0,int(center)-2),min(len(tt),int(center)+3)):
     self.count[w][tt[j]]+=1/(1+abs(j-center))
  self.lex={w:max(c,key=lambda z:c[z]/(self.tfreq[z]**.35)) for w,c in self.count.items()};self.count=None
  return self
 def predict(self,source):
  if source in self.memory:return self.memory[source]
  return detok([self.lex.get(w.lower(),w) for w in TOKEN.findall(source)])
def run(name):
 t=time.time();rows=read_data('machine_translation',name,'train');pairs=[mt_fields(r,name) for r in rows];m=LexicalMT().fit(pairs)
 ev=read_data('machine_translation',name,'test');e=[mt_fields(r,name) for r in ev];p=[m.predict(s) for s,tgt in e]
 result('machine_translation',name,1,'Training-only diagonal-window lexical association counts and exact translation memory',len(rows),len(ev),mt_metrics(p,[tgt for s,tgt in e]),t)
if __name__=='__main__':run(sys.argv[1])
