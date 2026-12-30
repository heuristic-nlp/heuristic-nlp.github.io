import json
import math
from common import ROOT,SUITES,PRIMARY,split_name
from statistics import mean
from pathlib import Path

sizes={
    "ag_news":(120000,7600),"imdb":(25000,25000),"sst2":(67349,872),
    "conll2003":(14041,3453),"ud_ewt_pos":(12544,2077),"wnut17":(3394,1287),
    "snli":(549367,9824),"mrpc":(3668,1725),"stsb":(5749,1500),
    "squad_v1":(87599,10570),"squad_v2":(130319,11873),"adversarial_qa":(30000,3000),
    "multi30k_en_de":(29000,1000),"iwslt2017_en_de":(205977,8079),
    "opus_books_en_fr":(114376,6355)
}
result=ROOT/"results"
for it in (1,2,3):
    target={f"{cat}__{name}.json" for cat,ns in SUITES.items() for name in ns}
    assert {p.name for p in (result/f"iter{it}").glob("*.json")}==target
rows=[]
for cat,names in SUITES.items():
    for name in names:
        metric=PRIMARY.get(name,"accuracy")
        row=dict(category=cat,dataset=name,metric=metric)
        for it in (1,2,3):
            d=json.loads((result/f"iter{it}"/f"{cat}__{name}.json").read_text())
            assert (d["iteration"],d["category"],d["dataset"],d["eval_split"])==(it,cat,name,split_name(name))
            ntrain,neval=sizes[name]
            if name=="opus_books_en_fr":
                from common import DATA
                ids=json.loads((DATA/cat/name/"split_indices.json").read_text())
                ntrain,neval=len(ids["train"]),len(ids["test"])
                assert not set(ids["train"])&set(ids["test"])
            assert (d["num_train"],d["num_eval"])==(ntrain,neval),(name,d["num_train"],d["num_eval"])
            assert d["method"] and d["elapsed_sec"]>0
            assert all(math.isfinite(x) and -100<=x<=100 for x in d["metrics"].values())
            additional={"conll2003":["token_accuracy"],"wnut17":["token_accuracy"],"mrpc":["f1"],
                        "stsb":["pearson","spearman"],**dict.fromkeys(SUITES["machine_translation"],["chrf"]),
                        **dict.fromkeys(SUITES["extractive_qa"],["em"])}
            assert set([metric]+additional.get(name,[]))<=set(d["metrics"])
            row[f"iter{it}"]=d["metrics"][metric]
        row["best_hl"]=max(row[f"iter{i}"] for i in (1,2,3))
        rows.append(row)
macro={c:mean(r[c] for r in rows) for c in ("iter1","iter2","iter3","best_hl")}
out=dict(model_dir=ROOT.name,scale="0-100",num_benchmarks=len(rows),num_runs=45,benchmarks=rows,macro_average=macro,
         best_hl_definition="Per-benchmark maximum across the three official runs; its macro is the mean of those maxima.")
(result/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
for row in rows: print(row["dataset"],row["metric"],*(f"{row[k]:.2f}" for k in macro))
print("MACRO",*(f"{v:.2f}" for v in macro.values()))

