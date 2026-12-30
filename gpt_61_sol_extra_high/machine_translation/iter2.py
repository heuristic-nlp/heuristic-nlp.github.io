import sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from mt_core_v2 import PhraseMT

def run(name):
 t=time.time();rows=read_data('machine_translation',name,'train');pairs=[mt_fields(r,name) for r in rows];a,b=internal_split(len(rows),.06);dev=[pairs[i] for i in b[:160]];m=PhraseMT().fit([pairs[i] for i in a]);scores=[]
 for w in [.05,.15,.35]:scores.append(mt_metrics([m.translate(s,w) for s,t in dev],[t for s,t in dev])['bleu'])
 weight=[.05,.15,.35][int(np.argmax(scores))];del m;gc.collect();m=PhraseMT().fit(pairs)
 ev=read_data('machine_translation',name,'test');ee=[mt_fields(r,name) for r in ev];p=[m.translate(s,weight) for s,t in ee]
 result('machine_translation',name,2,'Sparse IBM-1 expectation maximization, consistent phrase extraction and count-bigram beam dynamic programming',len(rows),len(ev),mt_metrics(p,[t for s,t in ee]),t,{'internal_validation':{'lm_weight_grid':[.05,.15,.35],'bleu':scores,'chosen_lm_weight':weight,'num_dev':len(dev),'seed':42},'fit_statistics':m.fit_info})
if __name__=='__main__':run(sys.argv[1])
