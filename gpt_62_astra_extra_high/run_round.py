import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from common import ROOT,SUITES

iteration=int(sys.argv[1])
# Isolate per-dataset processes and pin all numerical libraries to one worker.
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONHASHSEED="0",PYTHONPATH=str(ROOT/".deps"))
logs=ROOT/"logs"/f"iter{iteration}"
logs.mkdir(parents=True,exist_ok=True)
def run(task):
    cat,name=task
    dst=ROOT/"results"/f"iter{iteration}"/f"{cat}__{name}.json"
    if dst.exists(): return 0
    with (logs/(name+".log")).open("a") as f:
        ret=subprocess.run([sys.executable,str(ROOT/cat/f"iter{iteration}.py"),name],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=ROOT).returncode
    print(name,ret,flush=True)
    return ret
with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
    codes=list(pool.map(run,[(c,n) for c,ns in reversed(SUITES.items()) for n in ns]))
sys.exit(int(any(codes)))
