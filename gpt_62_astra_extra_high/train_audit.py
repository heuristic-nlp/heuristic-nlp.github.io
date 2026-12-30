from collections import Counter
from common import SUITES,read_split
from development import development_rows
import numpy as np

for cat,names in SUITES.items():
    for name in names:
        rows=read_split(cat,name,"train")
        fit,dev=development_rows(rows,cat,350)
        if cat=="extractive_qa":
            sizes=[len(a.split()) for x,g in dev for a in g["text"]]
            print(name,"median_answer_words",np.median(sizes),"empty_fraction",sum(not y["text"] for x,y in dev)/len(dev))
        elif cat=="sequence_labeling":
            lex={w.lower() for x,y in fit for w in x}
            tags=[t for x,y in dev for w,t in zip(x,y) if w.lower() not in lex]
            print(name,"unknown_tokens",len(tags),"tag_counts",Counter(tags).most_common(5))
        elif cat=="text_classification":
            print(name,"median_length",np.median([len(x.split()) for x,y in dev]))
        elif cat=="machine_translation":
            lex=set(x for x,y in fit)
            print(name,"exact_source_share",sum(x in lex for x,y in dev)/len(dev))
        else:
            print(name,"mean_word_jaccard_by_label",end=" ")
            bins={}
            for (a,b),y in dev:
                x,z=set(a.lower().split()),set(b.lower().split())
                bins.setdefault(int(y),[]).append(len(x&z)/max(1,len(x|z)))
            print({k:round(np.mean(v),2) for k,v in sorted(bins.items())})
        del rows,fit,dev

