import json,hashlib,math,zipfile
from pathlib import Path
from common import OWN,DATASETS
PRIMARY={d:('entity_f1' if d in ['conll2003','wnut17'] else 'token_accuracy' if d=='ud_ewt_pos' else 'avg_corr' if d=='stsb' else 'f1' if c=='extractive_qa' else 'bleu' if c=='machine_translation' else 'accuracy') for c,ds in DATASETS.items() for d in ds}
EXPECTED_EVAL={'ag_news':7600,'imdb':25000,'sst2':872,'conll2003':3453,'ud_ewt_pos':2077,'wnut17':1287,'snli':9824,'mrpc':1725,'stsb':1500,'squad_v1':10570,'squad_v2':11873,'adversarial_qa':3000,'multi30k_en_de':1000,'iwslt2017_en_de':8079,'opus_books_en_fr':6355}
rows=[];results=[]
for category,ds in DATASETS.items():
 for dataset in ds:
  scores=[]
  for iteration in [1,2,3]:
   p=OWN/'results'/f'iter{iteration}'/f'{category}__{dataset}.json';r=json.loads(p.read_text());required=['iteration','category','dataset','method','eval_split','num_train','num_eval','metrics','elapsed_sec'];assert all(k in r for k in required),p
   assert (r['iteration'],r['category'],r['dataset'])==(iteration,category,dataset),p
   assert r['num_eval']==EXPECTED_EVAL[dataset],(dataset,r['num_eval'])
   assert r['num_train']>0 and r['elapsed_sec']>0,p
   value=float(r['metrics'][PRIMARY[dataset]]);assert math.isfinite(value) and 0<=value<=100,(p,value);scores.append(value);results.append(r)
  rows.append({'category':category,'dataset':dataset,'primary_metric':PRIMARY[dataset],'iter1':scores[0],'iter2':scores[1],'iter3':scores[2],'best_hl':max(scores)})
assert len(results)==45
for iteration in [1,2,3]:
 manifest=json.loads((OWN/'audit'/f'iter{iteration}_source_manifest.json').read_text())
 for rel,expected in manifest.items():assert hashlib.sha256((OWN/rel).read_bytes()).hexdigest()==expected,('source changed after iteration freeze',rel)
dependency_manifest=OWN/'audit'/'iter3_dependency_manifest.json'
if dependency_manifest.exists():
 for rel,expected in json.loads(dependency_manifest.read_text()).items():assert hashlib.sha256((OWN/rel).read_bytes()).hexdigest()==expected,('algorithm dependency changed',rel)
macro={key:sum(r[key] for r in rows)/15 for key in ['iter1','iter2','iter3','best_hl']}
summary={'model_directory':OWN.name,'completed_runs':45,'score_scale':'0-100','macro_definition':'Unweighted mean of the 15 designated primary metrics; Best HL is the per-dataset maximum across three iterations.','benchmarks':rows,'macro_average':macro,'all_results':results}
(OWN/'results'/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['| Benchmark | Iter 1 | Iter 2 | Iter 3 | Best HL |','|---|---:|---:|---:|---:|']
for row in rows:lines.append('| '+row['dataset']+' | '+' | '.join(f'{row[k]:.2f}' for k in ['iter1','iter2','iter3','best_hl'])+' |')
lines.append('| **15-benchmark Macro Average** | '+' | '.join(f'**{macro[k]:.2f}**' for k in ['iter1','iter2','iter3','best_hl'])+' |')
(OWN/'results'/'summary.md').write_text('\n'.join(lines)+'\n')
source_manifest={str(p.relative_to(OWN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OWN.rglob('*.py')) if '__pycache__' not in p.parts}
(OWN/'audit'/'final_source_manifest.json').write_text(json.dumps(source_manifest,indent=2)+'\n')
with zipfile.ZipFile(OWN/'results'/'benchmark_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(OWN.rglob('*')):
  if not p.is_file() or p.suffix=='.zip' or '__pycache__' in p.parts:continue
  if p.suffix in ['.py','.json','.md','.log','.txt']:z.write(p,str(p.relative_to(OWN)))
print('\n'.join(lines),flush=True)
print('VALIDATED_45_COMPLETED_RUNS',flush=True)
