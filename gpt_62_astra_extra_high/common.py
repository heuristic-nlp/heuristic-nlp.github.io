import argparse
import json
import re
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "benchmark"
SUITES = {
    "text_classification": ["ag_news", "imdb", "sst2"],
    "sequence_labeling": ["conll2003", "ud_ewt_pos", "wnut17"],
    "sentence_pair": ["snli", "mrpc", "stsb"],
    "extractive_qa": ["squad_v1", "squad_v2", "adversarial_qa"],
    "machine_translation": ["multi30k_en_de", "iwslt2017_en_de", "opus_books_en_fr"],
}
VALID = {"sst2", "stsb", "squad_v1", "squad_v2", "adversarial_qa"}
PRIMARY = {"conll2003":"entity_f1", "wnut17":"entity_f1", "ud_ewt_pos":"token_accuracy",
           "stsb":"avg_corr", **dict.fromkeys(SUITES["extractive_qa"],"f1"),
           **dict.fromkeys(SUITES["machine_translation"],"bleu")}

def split_name(name):
    return "validation" if name in VALID else "test"

def read_split(cat, name, split):
    base = DATA / cat / name
    ids = None
    path = base / (split + ".jsonl")
    if name == "opus_books_en_fr":
        ids = set(json.loads((base/"split_indices.json").read_text())[split])
        path = base / "train.jsonl"
    rows = []
    with path.open() as handle:
        for i, line in enumerate(handle):
            if ids is not None and i not in ids:
                continue
            r = json.loads(line)
            if cat == "text_classification":
                x, y = r.get("text",r.get("sentence")), r["label"]
            elif cat == "sequence_labeling":
                x, y = r["tokens"], r["upos" if name=="ud_ewt_pos" else "ner_tags"]
                if not x: continue
                assert len(x)==len(y)
            elif cat == "sentence_pair":
                x = (r["premise"], r["hypothesis"]) if name=="snli" else (r["sentence1"], r["sentence2"])
                y = r["label"]
                if name=="snli" and y==-1: continue
            elif cat == "extractive_qa":
                x, y = (r["question"],r["context"]), r["answers"]
            else:
                pair = r.get("translation",r)
                x, y = pair["en"], pair["fr" if name=="opus_books_en_fr" else "de"]
            rows.append((x,y))
    if ids is not None: assert len(rows)==len(ids)
    return rows

DROP_PUNCT = str.maketrans("", "", string.punctuation)
def normalized(s):
    return re.sub(r"\b(a|an|the)\b"," ",s.lower().translate(DROP_PUNCT)).split()

def qa_score(answer, gold, v2=False):
    a = normalized(answer)
    refs = [normalized(s) for s in gold["text"]]
    if v2: refs = [r for r in refs if r]
    em = f1 = 0.0
    for r in refs or [[]]:
        em = max(em, float(a==r))
        common = sum((Counter(a) & Counter(r)).values())
        val = 2 * common / (len(a)+len(r)) if common else float(v2 and a==r)
        f1 = max(f1, val)
    return em, f1

def metrics(cat, name, gold, pred):
    from sklearn.metrics import accuracy_score, f1_score
    assert len(gold)==len(pred)
    if cat=="extractive_qa":
        em, f1 = np.mean([qa_score(p,g,name=="squad_v2") for g,p in zip(gold,pred)], axis=0)
        return {"f1":100*f1,"em":100*em}
    if cat=="machine_translation":
        import sacrebleu
        return {"bleu":sacrebleu.corpus_bleu(pred,[gold]).score,
                "chrf":sacrebleu.corpus_chrf(pred,[gold]).score}
    if cat=="sequence_labeling":
        assert all(len(g)==len(p) for g,p in zip(gold,pred))
        out={"token_accuracy":100*sum(a==b for g,p in zip(gold,pred) for a,b in zip(g,p))/sum(map(len,gold))}
        if name!="ud_ewt_pos":
            from seqeval.metrics import f1_score as bio_f1
            names=json.loads((DATA/cat/name/"metadata.json").read_text())["label_schemas"]["ner_tags"]["names"]
            out["entity_f1"]=100*bio_f1([[names[t] for t in row] for row in gold],
                                        [[names[t] for t in row] for row in pred])
        return out
    if name=="stsb":
        from scipy.stats import pearsonr,spearmanr
        a,b=pearsonr(gold,pred).statistic,spearmanr(gold,pred).statistic
        return {"avg_corr":50*(a+b),"pearson":100*a,"spearman":100*b}
    out={"accuracy":100*accuracy_score(gold,pred)}
    if name=="mrpc": out["f1"]=100*f1_score(gold,pred)
    return out

def execute(filepath, method, trainer):
    file=Path(filepath)
    cat=file.parent.name
    it=int(file.stem[-1])
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=SUITES[cat])
    name=parser.parse_args().dataset
    dst=ROOT/"results"/file.stem/(cat+"__"+name+".json")
    if dst.exists(): raise SystemExit("Official result already recorded")
    start=time.monotonic()
    train=read_split(cat,name,"train")
    predict=trainer(train,name)
    # Official inputs are loaded only after training and optional development selection finish.
    ev=read_split(cat,name,split_name(name))
    pred=list(predict([x for x,_ in ev]))
    scores=metrics(cat,name,[y for _,y in ev],pred)
    result=dict(iteration=it,category=cat,dataset=name,method=method,eval_split=split_name(name),
                num_train=len(train),num_eval=len(ev),metrics=scores,elapsed_sec=round(time.monotonic()-start,2))
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(dst)
    print(json.dumps(result),flush=True)

