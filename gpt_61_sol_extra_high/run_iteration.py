import sys,os,json,time,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from common import OWN,DATASETS
iteration=int(sys.argv[1]);jobs=int(os.environ.get('BENCHMARK_CONCURRENCY','3'))
audit=OWN/'audit';audit.mkdir(exist_ok=True)
manifest={}
for category in DATASETS:
 p=OWN/category/f'iter{iteration}.py';manifest[str(p.relative_to(OWN))]=hashlib.sha256(p.read_bytes()).hexdigest()
(audit/f'iter{iteration}_source_manifest.json').write_text(json.dumps(manifest,indent=2))
def run_one(category,name):
 out=OWN/'results'/f'iter{iteration}'/f'{category}__{name}.json'
 if out.exists():return category,name,'ALREADY_COMPLETE'
 log=OWN/'logs'/f'iter{iteration}__{category}__{name}.log';log.parent.mkdir(exist_ok=True)
 print('START',iteration,category,name,flush=True)
 with log.open('w') as f:
  r=subprocess.run([sys.executable,str(OWN/category/f'iter{iteration}.py'),name],cwd=OWN,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'{category}/{name} failed; own log: {log}')
 d=json.loads(out.read_text()); print('DONE',iteration,category,name,d['metrics'],flush=True)
 return category,name,'DONE'
errors=[]
with ThreadPoolExecutor(max_workers=jobs) as ex:
 fs=[ex.submit(run_one,c,d) for c,ds in DATASETS.items() for d in ds]
 for f in as_completed(fs):
  try:f.result()
  except Exception as e:errors.append(str(e));print('ERROR',str(e),flush=True)
if errors:raise SystemExit('\n'.join(errors))
print('ITERATION_COMPLETE',iteration,flush=True)
