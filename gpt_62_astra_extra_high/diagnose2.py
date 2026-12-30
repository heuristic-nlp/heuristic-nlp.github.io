import importlib.util
import random
from common import SUITES,ROOT,read_split,metrics,PRIMARY
from development import development_rows

rng=random.Random(311)
for cat,names in SUITES.items():
    spec=importlib.util.spec_from_file_location("round2_"+cat,ROOT/cat/"iter2.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    for name in names:
        data=read_split(cat,name,"train")
        train,dev=development_rows(data,cat,120)
        train=rng.sample(train,min(len(train),9000))
        if cat=="extractive_qa":
            model=m.SpanModel(train)
            from common import qa_score
            ranks=[max(qa_score(p[0],y,name=="squad_v2")[1] for p in model.candidates(*x)) for x,y in dev]
            first=[qa_score(model.best(x)[0],y,name=="squad_v2")[1] for x,y in dev]
            print(name,"top1 / oracle top20",sum(first)/len(first),sum(ranks)/len(ranks),flush=True)
        elif cat=="machine_translation":
            model=m.Translator(train)
            hyp=[model.translate(x) for x,y in dev];model.close()
            print(name,"output/reference word ratio",sum(len(p.split()) for p in hyp)/sum(len(y.split()) for x,y in dev),flush=True)
        else:
            pred=list(m.fit(train,name)([x for x,y in dev]))
            if cat=="sequence_labeling":
                known={w.lower() for x,y in train for w in x}
                counts=[[0,0],[0,0]]
                for (x,y),ps in zip(dev,pred):
                    for w,t,p in zip(x,y,ps):
                        c=counts[int(w.lower() not in known)];c[0]+=t==p;c[1]+=1
                print(name,"known/unknown tag accuracy",[round(a/max(1,b),3) for a,b in counts],flush=True)
            else:
                print(name,"reduced-fit training holdout",metrics(cat,name,[y for x,y in dev],pred),flush=True)

