import importlib.util
from common import *
spec=importlib.util.spec_from_file_location('qa_first',OWN/'extractive_qa'/'iter1.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
all_results={}
for name in DATASETS['extractive_qa']:
 rows=read_data('extractive_qa',name,'train');a,b=internal_split(len(rows));model=m.SpanModel().fit([rows[i] for i in a]);vals=[];length=[]
 for i in b[:200]:
  r=rows[i]
  if not r['answers']['text']:continue
  cs=model.candidates(r,2000);scores=[answer_scores(c[0],r['answers']['text'])[0] for c in cs];vals.append([max(scores[:k]) if scores else 0 for k in [1,64,160,2000]]);length.append(len(m.TOKEN.findall(r['answers']['text'][0])))
 all_results[name]={'internal_oracle_f1_at_1_64_160_all':(100*np.mean(vals,axis=0)).tolist(),'gold_length_quantiles':np.quantile(length,[.25,.5,.75,.95]).tolist(),'num_dev_answerable':len(vals)}
 print(name,all_results[name],flush=True)
p=OWN/'audit'/'training_qa_candidate_diagnostics.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(all_results,indent=2))
