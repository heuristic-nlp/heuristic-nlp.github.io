from bench import *
from extractive_qa.iter1 import fit as baseline,rx
for d in CATEGORIES['extractive_qa']:
    c='extractive_qa'
    r=records(c,d,'train')
    x=inputs(c,d,r)
    y=labels(c,d,r)
    i,j=partition(x,d,1200)
    p=baseline(d,take(x,i),take(y,i))(take(x,j))
    n=Counter()
    for a,b,t in zip(take(y,j),p,take(x,j)):
        if not a['text']:n['null']+=1;continue
        g=a['text'][0]
        n['answerable']+=1
        n['short<=6']+=len(rx.findall(g))<=6
        n['first_in_query']+=int(bool(g.split()) and g.split()[0].lower() in t[0].lower().split())
        n['no_overlap']+=qa_item(d,a,b)[0]==0
        n['first_upper_or_digit']+=int(bool(g) and (g[0].isupper() or g[0].isdigit()))
    report(d,dict(n))
for d in CATEGORIES['sequence_labeling']:
    c='sequence_labeling'
    from sequence_labeling.iter1 import fit
    r=records(c,d,'train')
    x=inputs(c,d,r)
    y=labels(c,d,r)
    i,j=partition(x,d,1200)
    known={w for s in take(x,i) for w in s}
    p=fit(d,take(x,i),take(y,i))(take(x,j))
    n=Counter()
    for sent,g,t in zip(take(x,j),take(y,j),p):
        for w,a,b in zip(sent,g,t):
            n['errors']+=a!=b
            n['unseen_errors']+=a!=b and w not in known
            n['false_O']+=a!=b and b=='O'
    report(d,dict(n))
