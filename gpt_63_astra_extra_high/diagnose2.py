from bench import *
from extractive_qa.iter2 import learn,parse,priors,idfs,boundaries
for d in ['squad_v1','adversarial_qa']:
    c='extractive_qa'
    r=records(c,d,'train')
    x,y=inputs(c,d,r),labels(c,d,r)
    del r
    i,j=partition(x,d,2100)
    tx,ty,z,g=take(x,i),take(y,i),take(x,j),take(y,j)
    model=learn(tx,ty)
    h=model(z)
    D=idfs(tx)
    H=priors(tx,ty)
    totals=Counter()
    for p,a,(s,prob) in zip(z,g,h):
        ctx=parse(p,D,H,depth=10)
        u,v=boundaries(ctx,a)
        f,em=qa_item(d,a,s)
        totals['examples']+=1
        totals['gold_in_best2']+=int(any(l<=u<r for _,l,r,*_ in ctx[8][:2]))
        totals['gold_in_best4']+=int(any(l<=u<r for _,l,r,*_ in ctx[8][:4]))
        totals['overlap_without_exact']+=int(f>0 and not em)
        totals['gold_is_longer']+=int(f>0 and len(norm(s))<len(norm(a['text'][0])))
        totals['no_overlap']+=int(f==0)
    report(d,dict(totals))
