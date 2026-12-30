import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from machine_translation.iter1 import toks,detok
import tempfile,subprocess
def METHOD(d):return 'Diagonal EM word alignment, consistent phrase counts and monotone bigram beam decoder with internal BLEU calibration'
def words(s,fr):
    if fr:return re.findall(r"\d+(?:[.,]\d+)+|\w+['’]|\w+|[^\w\s]",s)
    return toks(s)
def encode(t,v):return [v.setdefault(w,len(v)) for w in t]
def corpus_file(path,x,y,fr):
    src={None:0}
    dest={None:0,'<s>':1,'</s>':2}
    n=0
    with open(path,'w') as f:
        f.write(' '*60+'\n')
        for a,b in zip(x,y):
            u=[w.lower() for w in toks(a)]
            v=words(b,fr)
            if not(0<len(u)<=64 and 0<len(v)<=64 and max(len(u)/len(v),len(v)/len(u))<=3):continue
            e,h=encode(u,src),encode(v,dest)
            f.write(' '.join(map(str,[len(e),len(h)]+e+h))+'\n')
            n+=1
        f.seek(0)
        f.write(str(len(src))+' '+str(len(dest)))
    report('alignment sentences',n,'vocabulary',len(src),len(dest))
    return src,list(dest)
def translator(d,x,y,version,grid):
    i,j=partition(x,d,650)
    fr=d=='opus_books_en_fr'
    with tempfile.TemporaryDirectory(dir=W/'tmp') as tmp:
        train=Path(tmp)/'corpus'
        src,vocab=corpus_file(train,take(x,i),take(y,i),fr)
        binary=W/'machine_translation'/('decode'+str(version))
        proc=subprocess.Popen([str(binary),str(train)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        if proc.stdout.readline().strip()!='ready':raise RuntimeError('alignment failed')
    def translate(z,weights):
        result=[]
        for s in z:
            t=toks(s)
            if not t:result.append('');continue
            enc=[src.get(w.lower(),0) for w in t]
            proc.stdin.write(' '.join(map(str,[len(t),*weights,*enc]))+'\n')
            line=proc.stdout.readline()
            if not line:raise RuntimeError('decoder exited')
            out=[vocab[u] if u>=0 else t[-u-1] for u in map(int,line.split())]
            hyp=detok(out)
            if fr:hyp=re.sub(r"(\w['’]) ",r'\1',hyp)
            result.append(hyp)
        return result
    import sacrebleu
    z,ref=take(x,j),take(y,j)
    scores=[sacrebleu.corpus_bleu(translate(z,w),[ref]).score for w in grid]
    best=grid[int(np.argmax(scores))]
    report('inner BLEU',scores,'selected',best)
    def evaluate(z):
        out=translate(z,best)
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('decoder failed')
        return out
    return evaluate
def fit(d,x,y):
    return translator(d,x,y,2,[(a,b) for a in (.22,.42,.65) for b in (.9,1.7,2.6,3.4)])

if __name__=='__main__': run('machine_translation',2,fit,METHOD)
