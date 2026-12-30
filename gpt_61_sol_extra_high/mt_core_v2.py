"""Train-only sparse IBM-1 EM, consistent phrases, count LM and beam DP."""
import re,math,time
from collections import Counter,defaultdict
import numpy as np
from scipy import sparse
from numba import njit
TOKEN=re.compile(r"\w+(?:['’]\w+)?|[^\w\s]",re.UNICODE)
def detok(words):
 s=' '.join(words);s=re.sub(r'\s+([.,!?;:%)\]}])',r'\1',s);s=re.sub(r'([(\[{])\s+',r'\1',s);s=re.sub(r"\b([A-Za-zÀ-ÿ])\s+['’]\s+",r"\1'",s);return s
@njit(cache=True)
def make_coo(sf,tf,sb,tb):
 total=0
 for k in range(len(sb)-1):total+=(sb[k+1]-sb[k])*(tb[k+1]-tb[k])
 rr=np.empty(total,np.int32);cc=np.empty(total,np.int32);at=0
 for k in range(len(sb)-1):
  for i in range(sb[k],sb[k+1]):
   for j in range(tb[k],tb[k+1]):rr[at]=sf[i];cc[at]=tf[j];at+=1
 return rr,cc
@njit(cache=True)
def lookup(indptr,indices,s,t):
 lo=indptr[s];hi=indptr[s+1]
 while lo<hi:
  mid=(lo+hi)//2
  if indices[mid]<t:lo=mid+1
  else:hi=mid
 return lo if lo<indptr[s+1] and indices[lo]==t else -1
@njit(cache=True)
def em_fit(sf,tf,sb,tb,ip,ix,p,rounds):
 for epoch in range(rounds):
  counts=np.full(len(p),1e-9)
  for k in range(len(sb)-1):
   for j in range(tb[k],tb[k+1]):
    z=0.
    for i in range(sb[k],sb[k+1]):
     edge=lookup(ip,ix,sf[i],tf[j])
     if edge>=0:z+=p[edge]
    if z>0:
     for i in range(sb[k],sb[k+1]):
      edge=lookup(ip,ix,sf[i],tf[j])
      if edge>=0:counts[edge]+=p[edge]/z
  for s in range(len(ip)-1):
   a=ip[s];b=ip[s+1];den=counts[a:b].sum()
   if den>0:p[a:b]=counts[a:b]/den
 return p
@njit(cache=True)
def align_all(sf,tf,sb,tb,ip,ix,p,diagonal):
 align=np.full(len(tf),-1,np.int32)
 for k in range(len(sb)-1):
  ns=sb[k+1]-sb[k]-1;nt=tb[k+1]-tb[k]
  for jj in range(nt):
   best=-1e30;bi=-1
   for ii in range(1,ns+1):
    edge=lookup(ip,ix,sf[sb[k]+ii],tf[tb[k]+jj])
    if edge<0:continue
    score=np.log(p[edge]+1e-12)-diagonal*abs((ii-.5)/max(1,ns)-(jj+.5)/max(1,nt))
    if score>best:best=score;bi=ii-1
   align[tb[k]+jj]=bi
 return align
@njit(cache=True)
def extract_indices(sb,tb,align,max_phrase):
 # Maximum four source starts per token; each interval has one consistent minimal target interval.
 cap=(sb[-1]-len(sb)+1)*max_phrase
 sent=np.empty(cap,np.int32);aa=np.empty(cap,np.int16);bb=np.empty(cap,np.int16);cc=np.empty(cap,np.int16);dd=np.empty(cap,np.int16);n=0
 for k in range(len(sb)-1):
  ns=sb[k+1]-sb[k]-1;nt=tb[k+1]-tb[k]
  if ns>80 or nt>100:continue
  for a in range(ns):
   for b in range(a+1,min(ns,a+max_phrase)+1):
    left=nt;right=-1
    for j in range(nt):
     s=align[tb[k]+j]
     if a<=s<b:left=min(left,j);right=max(right,j)
    if right<left or right-left+1>max_phrase+3:continue
    valid=True
    for j in range(left,right+1):
     s=align[tb[k]+j]
     if s>=0 and not(a<=s<b):valid=False;break
    if valid:
     sent[n]=k;aa[n]=a;bb[n]=b;cc[n]=left;dd[n]=right+1;n+=1
 return sent[:n],aa[:n],bb[:n],cc[:n],dd[:n]
class PhraseMT:
 def __init__(self,rounds=4,max_phrase=4,beam=5):self.rounds=rounds;self.max_phrase=max_phrase;self.beam=beam
 def fit(self,pairs):
  self.memory={};self.sc=Counter();self.tc=Counter();self.sv={'<NULL>':0};self.tv={};self.casev={};self.cases=[];src=[];trg=[];case=[];self.uni=Counter();self.bi=Counter();self.tri=Counter()
  def encode(words,v):
   out=[]
   for w in words:
    if w not in v:v[w]=len(v)
    out.append(v[w])
   return out
  for a,b in pairs:
   self.memory.setdefault(a,b);ss=[w.lower() for w in TOKEN.findall(a)][:90];raw=TOKEN.findall(b)[:100];tt=[w.lower() for w in raw]
   self.sc.update(ss);self.tc.update(tt);s=encode(ss,self.sv);t=encode(tt,self.tv);c=encode(raw,self.casev);src.append(s);trg.append(t);case.append(c)
   seq=['<s>']+tt+['</s>'];self.uni.update(seq);self.bi.update(zip(seq[:-1],seq[1:]));self.tri.update(zip(['<s>']+seq[:-2],seq[:-1],seq[1:]))
  self.cases=[None]*len(self.casev)
  for w,i in self.casev.items():self.cases[i]=w
  sb=np.zeros(len(src)+1,np.int64);tb=sb.copy();sb[1:]=np.cumsum([len(s)+1 for s in src]);tb[1:]=np.cumsum([len(t) for t in trg]);sf=np.array([x for s in src for x in [0]+s],np.int32);tf=np.array([x for t in trg for x in t],np.int32)
  rr,cc=make_coo(sf,tf,sb,tb);co=sparse.coo_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(self.sv),len(self.tv))).tocsr();del rr,cc
  # Keep observed translation candidates; pruning is based exclusively on training counts.
  ips=[0];ixs=[];vals=[];tfreq=np.array([self.tc[w] for w in self.tv],float)
  for s in range(co.shape[0]):
   a,b=co.indptr[s:s+2];ix=co.indices[a:b];v=co.data[a:b]/np.power(tfreq[ix]+1,.35);keep=2048 if s==0 else 80
   if len(v)>keep:
    take=np.argpartition(v,-keep)[-keep:];ix=ix[take];v=v[take]
   order=np.argsort(ix);ix=ix[order];v=v[order];ixs.extend(ix.tolist());vals.extend((v/max(1e-20,v.sum())).tolist());ips.append(len(ixs))
  ip=np.array(ips,np.int64);ix=np.array(ixs,np.int32);p=np.array(vals,np.float64);del co,ips,ixs,vals
  p=em_fit(sf,tf,sb,tb,ip,ix,p,self.rounds);align=align_all(sf,tf,sb,tb,ip,ix,p,1.4)
  indices=extract_indices(sb,tb,align,self.max_phrase);counts=defaultdict(Counter)
  for k,a,b,c,d in zip(*indices):counts[tuple(src[k][a:b])][tuple(case[k][c:d])]+=1
  self.phrases={}
  for key,c in counts.items():
   total=sum(c.values());self.phrases[key]=[(tuple(self.cases[j] for j in val),math.log(cnt/total),cnt) for val,cnt in c.most_common(4)]
  # Fall back to single-token IBM probabilities when phrase extraction has no entry.
  invt=[None]*len(self.tv)
  for w,j in self.tv.items():invt[j]=w
  surface=defaultdict(Counter)
  for w,n in self.tc.items():surface[w][w]+=n
  for w in self.casev:surface[w.lower()][w]+=sum(1 for unused in [0])
  self.lex={}
  for word,s in self.sv.items():
   if s==0:continue
   a,b=ip[s:s+2]
   if a<b:
    opts=np.argsort(p[a:b])[-3:][::-1];self.lex[word]=[(invt[ix[a+j]],float(np.log(p[a+j]+1e-12))) for j in opts]
  self.total=sum(self.uni.values());self.fit_info={'source_vocab':len(self.sv),'target_vocab':len(self.tv),'phrase_keys':len(self.phrases),'ibm_em_rounds':self.rounds,'max_phrase':self.max_phrase}
  return self
 def lm(self,words,hist,trigram=False):
  h=list(hist);score=0.
  for raw in words:
   w=raw.lower();u=h[-1] if h else '<s>';pu=(self.uni[w]+.1)/(self.total+.1*len(self.uni));pb=(self.bi[(u,w)]+5*pu)/(self.uni[u]+5)
   if trigram:
    v=h[-2] if len(h)>1 else '<s>';pr=(self.tri[(v,u,w)]+3*pb)/(self.bi[(v,u)]+3)
   else:pr=pb
   score+=math.log(pr+1e-15);h.append(w)
  return score,tuple(h[-2:])
 def translate(self,source,lmweight=.15,trigram=False,beam=None):
  if source in self.memory:return self.memory[source]
  raw=TOKEN.findall(source);words=[w.lower() for w in raw];ids=[self.sv.get(w,-1) for w in words];n=len(words);beam=beam or self.beam;stacks=[[] for _ in range(n+1)];stacks[0]=[(0.,(),('<s>','<s>'))]
  for i in range(n):
   states=sorted(stacks[i],key=lambda z:z[0],reverse=True)[:beam]
   if not states:continue
   options=[]
   for length in range(1,min(self.max_phrase,n-i)+1):
    key=tuple(ids[i:i+length]);opts=self.phrases.get(key)
    if opts:
     for out,lp,cnt in opts[:3]:options.append((length,out,lp+.12*math.log1p(cnt)))
    elif length==1:
     for w,lp in self.lex.get(words[i],[(raw[i],-5.)])[:2]:options.append((1,(w,),lp))
   for score,out,hist in states:
    for length,phrase,lp in options:
     lm,nh=self.lm(phrase,hist,trigram);ns=score+lp+lmweight*lm+.08*len(phrase);stacks[i+length].append((ns,out+phrase,nh))
   for j in range(i+1,min(n,i+self.max_phrase)+1):
    if len(stacks[j])>beam*12:stacks[j]=sorted(stacks[j],key=lambda z:z[0],reverse=True)[:beam*3]
  if not stacks[n]:return source
  best=max(stacks[n],key=lambda z:z[0]+lmweight*self.lm(('</s>',),z[2],trigram)[0]);return detok(best[1])
