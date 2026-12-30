import json
import zlib
from pathlib import Path
import numpy as np
from common import ROOT

def development_rows(rows, category, cap=None):
    # Keep a passage (QA), premise (NLI), or exact source together across the split.
    chosen=[]
    fitting=[]
    for i,(x,y) in enumerate(rows):
        if category=="extractive_qa": key=x[1]
        elif category=="sentence_pair": key=x[0]
        elif isinstance(x,list): key="\x1f".join(x)
        else: key=x
        folded=zlib.crc32(key.encode()) % 20
        (chosen if folded==0 else fitting).append(i)
    if cap and len(chosen)>cap:
        chosen=sorted(np.random.default_rng(343).choice(chosen,cap,replace=False))
    return [rows[i] for i in fitting], [rows[i] for i in chosen]

def record(iteration, category, name, data):
    base=ROOT/"development"/f"iter{iteration}"
    base.mkdir(parents=True,exist_ok=True)
    (base/f"{category}__{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

