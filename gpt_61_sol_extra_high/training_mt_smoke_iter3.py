from common import *
from mt_core_v3 import AdvancedPhraseMT
rows=read_data('machine_translation','multi30k_en_de','train')[:250];pairs=[mt_fields(r,'multi30k_en_de') for r in rows];m=AdvancedPhraseMT().fit(pairs);pred,c=m.nearest([s for s,t in pairs[:4]]);print('MT3_TRAIN_SMOKE',m.fit_info,len(pred),c.tolist(),flush=True)
print('MT3_LOCAL_PERMUTATION_TRAIN_SMOKE',len(m.translate(pairs[0][0]+' extra',.1,swap_cost=.7)),flush=True)
