import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

def METHOD(d):return 'Question-conditioned answer shapes with IDF sentence retrieval and nearby anchor scoring'
rx=re.compile(r"\w+(?:[.,:/’'-]\w+)*|[^\w\s]")
def shape(w):
    return 'D' if any(c.isdigit() for c in w) else 'U' if w.isupper() else 'T' if w[0].isupper() else 'w' if w[0].isalnum() else 'p'
def key(q):
    t=q.lower().split()
    return ' '.join(t[:2] if t[:1]==['how'] else t[:1])
def idfs(x):
    contexts=set(r[1] for r in x)
    df=Counter(t for p in contexts for t in set(re.findall(r'\w+',p.lower())))
    return {t:1+math.log((len(contexts)+1)/(n+1)) for t,n in df.items()}
def fit(d,x,y):
    weights=idfs(x)
    counts=defaultdict(Counter)
    for (q,_),a in zip(x,y):
        if a['text']:
            toks=rx.findall(a['text'][0])
            if toks: counts[key(q)][shape(toks[0])]+=1
    def solve(q,p):
        terms={t:weights.get(t,5) for t in set(re.findall(r'\w+',q.lower()))}
        def score(s):
            common=set(re.findall(r'\w+',s.lower()))&terms.keys()
            return sum(terms[w] for w in sorted(common))/((len(s)+80)**0.2)
        line=max(re.split(r'(?<=[.!?])\s+',p),key=score)
        words=list(rx.finditer(line))
        if not words:return ''
        tokens=[w.group() for w in words]
        sh=list(map(shape,tokens))
        match=[(i,terms[t.lower()]) for i,t in enumerate(tokens) if t.lower() in terms]
        prior=counts.get(key(q),{})
        z=sum(prior.values())+5
        def val(i):
            proximity=sum(w/(1+abs(i-j)) for j,w in match)
            return proximity+2.4*math.log(0.03+prior.get(sh[i],0)/z)+1.2*(sh[i]!='w')-10*(tokens[i].lower() in terms)-20*(sh[i]=='p')
        i=max(range(len(words)),key=val)
        j=i
        if sh[i] in 'TU':
            while i>0 and sh[i-1] in 'TU' and tokens[i-1].lower() not in terms:i-=1
            while j+1<len(words) and sh[j+1] in 'TU' and tokens[j+1].lower() not in terms:j+=1
        elif sh[i]=='w' and j+1<len(words) and sh[j+1]=='w' and tokens[j+1].lower() not in terms:j+=1
        return line[words[i].start():words[j].end()]
    return lambda z:[solve(q,p) for q,p in z]

if __name__=='__main__': run('extractive_qa',1,fit,METHOD)
