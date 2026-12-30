import sys,time,gc,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from mt_core_v3 import AdvancedPhraseMT

def run(name):
 t=time.time();rows=read_data('machine_translation',name,'train');pairs=[mt_fields(r,name) for r in rows];a=[];b=[]
 for i,(s,tgt) in enumerate(pairs):
  (b if int(hashlib.sha1(' '.join(tok(s)).encode()).hexdigest()[:8],16)%17==0 else a).append(i)
 b=np.random.RandomState(42).permutation(b)[:200];dev=[pairs[i] for i in b];m=AdvancedPhraseMT().fit([pairs[i] for i in a]);retrieved,confidence=m.nearest([s for s,tgt in dev]);configs=[]
 for weight in [.1,.25]:
  for swap in [None,.7]:
   phrase=[m.translate(s,weight,swap_cost=swap) for s,tgt in dev]
   for threshold in [.5,.7,.9,1.01]:
    p=[r if c>=threshold else h for r,c,h in zip(retrieved,confidence,phrase)];score=mt_metrics(p,[tgt for s,tgt in dev])['bleu'];configs.append((score,weight,swap,threshold))
 best=max(configs,key=lambda x:x[0]);del m;gc.collect();m=AdvancedPhraseMT().fit(pairs)
 ev=read_data('machine_translation',name,'test');ee=[mt_fields(r,name) for r in ev];source=[s for s,tgt in ee];retrieved,confidence=m.nearest(source);p=[r if c>=best[3] else m.translate(s,best[1],swap_cost=best[2]) for s,r,c in zip(source,retrieved,confidence)]
 result('machine_translation',name,3,'Six-round IBM EM with longer phrases, count-trigram beam/local permutations and confidence-gated training translation retrieval',len(rows),len(ev),mt_metrics(p,[tgt for s,tgt in ee]),t,{'internal_validation':{'grid':[{'bleu':s,'lm_weight':w,'swap_cost':sw,'retrieval_threshold':th} for s,w,sw,th in configs],'chosen':{'lm_weight':best[1],'swap_cost':best[2],'retrieval_threshold':best[3]},'num_internal_train':len(a),'num_dev':len(dev),'holdout':'normalized-source hash groups','seed':42},'fit_statistics':m.fit_info})
if __name__=='__main__':run(sys.argv[1])
