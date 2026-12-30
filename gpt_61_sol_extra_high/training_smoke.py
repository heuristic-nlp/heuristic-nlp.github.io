import importlib.util
from common import *
def module(cat,it):
 spec=importlib.util.spec_from_file_location(cat+str(it),OWN/cat/f'iter{it}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=module('sequence_labeling',2);r=read_data('sequence_labeling','wnut17','train')[:80];names=metadata('sequence_labeling','wnut17')['label_schemas']['ner_tags']['names'];model=m.RidgeTagger().fit(r,'ner_tags',names);print('SEQ_TRAIN_SMOKE',sum(len(model.decode(z,.02,0)) for z in model.emissions(r[:5])),flush=True)
m=module('sentence_pair',2);r=read_data('sentence_pair','mrpc','train')[:80];f=m.PairFeatures().fit(r,'mrpc');print('PAIR_TRAIN_SMOKE',f.transform(r[:5],'mrpc').shape,flush=True)
m=module('extractive_qa',2);r=read_data('extractive_qa','squad_v1','train')[:50];model=m.LearnedSpanModel().fit(r);print('QA_TRAIN_SMOKE',len(model.predict(r[0])[0]),flush=True)
from mt_core_v2 import PhraseMT
r=read_data('machine_translation','multi30k_en_de','train')[:200];p=[mt_fields(x,'multi30k_en_de') for x in r];model=PhraseMT().fit(p);print('MT_TRAIN_SMOKE',model.fit_info,flush=True)
print('ALL_TRAIN_ONLY_SMOKE_CHECKS_PASSED',flush=True)
