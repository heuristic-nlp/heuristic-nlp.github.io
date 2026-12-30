import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
import os
import re
import subprocess
import tempfile
from collections import Counter
from common import ROOT

TOKEN=re.compile(r"\w+(?:['’]\w+)?|[^\w\s]")
class Translator:
    def __init__(self,rows):
        self.sv={}; self.tv={}; self.targets=[""]; self.spaces=Counter(); counts=Counter()
        exe=Path(__file__).with_name("align")
        if not exe.exists():
            with tempfile.TemporaryDirectory(dir=ROOT) as d:
                build=Path(d)/"align"
                subprocess.run(["g++","-O3","-std=c++17",str(exe.with_suffix(".cpp")),"-o",str(build)],check=True)
                os.replace(build,exe)
        with tempfile.NamedTemporaryFile(mode="w",dir=ROOT,encoding="utf8") as f:
            for s,t in rows:
                src=[self.sv.setdefault(w.lower(),len(self.sv)+1) for w in TOKEN.findall(s)]
                tg=[]; end=0
                for m in TOKEN.finditer(t):
                    w=m.group()
                    k=self.tv.get(w)
                    if k is None:
                        k=len(self.targets); self.tv[w]=k; self.targets.append(w)
                    if tg:
                        counts[k]+=1; self.spaces[k]+=m.start()>end
                    tg.append(k); end=m.end()
                f.write(" ".join(map(str,src))+"\t"+" ".join(map(str,tg))+"\n")
            f.flush()
            self.proc=subprocess.Popen([str(exe),f.name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
            if self.proc.stdout.readline().strip()!="READY": raise RuntimeError("Alignment training failed")
        self.separate={k:2*self.spaces[k]>=v for k,v in counts.items()}
    def translate(self,source,lm=0.):
        tokens=TOKEN.findall(source)
        ids=[self.sv.get(w.lower(),len(self.sv)+i+1) for i,w in enumerate(tokens)]
        raw=dict(zip(ids,tokens))
        self.proc.stdin.write(str(lm)+"\t"+" ".join(map(str,ids))+"\n")
        line=self.proc.stdout.readline()
        if not line: raise RuntimeError("Translation worker stopped")
        out=[]
        for k in map(int,line.split()):
            if out and self.separate.get(k,True):out.append(" ")
            out.append(self.targets[k] if k>0 else raw[-k])
        return "".join(out)
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait()!=0: raise RuntimeError("Translation worker failed")

def fit(train,name):
    model=Translator(train)
    def predict(docs):
        try:
            for d in docs: yield model.translate(d)
        finally: model.close()
    return predict

METHOD="Position-biased IBM Model 1 EM alignment, consistent phrase extraction and monotone phrase decoding"

if __name__=="__main__": execute(__file__,METHOD,fit)

