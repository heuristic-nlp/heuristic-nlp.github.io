import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from sklearn.feature_extraction.text import CountVectorizer
def METHOD(d):return 'Sentence co-occurrence Dice bilingual dictionary with monotone lexical substitution'
rx=re.compile(r"\d+(?:[.,]\d+)+|\w+(?:['’]\w+)*|[^\w\s]")
def toks(s):return rx.findall(s)
def detok(words):
    return re.sub(r"\s+([,.!?:;%…)\]}])",r"\1",re.sub(r"([(\[{])\s+",r"\1",' '.join(words))).strip()
def fit(d,x,y):
    def vector(rows):
        v=CountVectorizer(analyzer=toks,min_df=2,binary=True,dtype=np.float32)
        m=v.fit_transform(rows)
        return m,np.asarray(m.sum(0)).ravel(),v.get_feature_names_out()
    a,fa,an=vector(x)
    b,fb,bn=vector(y)
    lex={}
    at=a.T.tocsr()
    for lo in range(0,len(an),4096):
        cross=(at[lo:lo+4096]@b).tocsr()
        for t in range(cross.shape[0]):
            i=t+lo
            s=an[i]
            if not s[0].isalpha():continue
            l,h=cross.indptr[t:t+2]
            if l==h:continue
            indices=cross.indices[l:h]
            sc=cross.data[l:h]/(fa[i]+fb[indices])
            k=int(np.argmax(sc))
            if cross.data[l+k]>=2:lex[s]=bn[indices[k]]
    return lambda z:[detok([lex.get(w,w) for w in toks(s)]) for s in z]

if __name__=='__main__': run('machine_translation',1,fit,METHOD)
