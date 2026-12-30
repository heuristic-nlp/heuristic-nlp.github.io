from bench import *
import subprocess,concurrent.futures
k=int(sys.argv[1])
assert k in (1,2,3)
jobs=sys.argv[2:] or list(SIZES)
assert len(jobs)==len(set(jobs)) and set(jobs)<=set(SIZES)
def work(d):
    c=next(c for c in CATEGORIES if d in CATEGORIES[c])
    if path(c,d,k).exists():return 0
    if (W/'logs'/f'iter{k}_{d}.official').exists():raise RuntimeError(d+' already reserved')
    report('starting',k,d)
    with open(W/'logs'/f'iter{k}_{d}.log','a') as sink:
        result=subprocess.run([sys.executable,'-u',str(W/c/f'iter{k}.py'),d],stdout=sink,stderr=subprocess.STDOUT)
    report('exit',k,d,result.returncode)
    return result.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('WORKERS',3))) as pool:
    sys.exit(int(any(list(pool.map(work,jobs)))))
