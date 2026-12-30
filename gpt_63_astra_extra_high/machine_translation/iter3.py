import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import *

from machine_translation.iter2 import translator
def METHOD(d):return 'Bidirectional EM lexical probabilities, expanded phrase spans, trigram interpolation and two-token beam recombination'
def fit(d,x,y):
    grid=[(lm,bonus) for lm in (.2,.38,.55) for bonus in (.15,.8,1.45,2.1,2.75)]
    return translator(d,x,y,3,grid)

if __name__=='__main__': run('machine_translation',3,fit,METHOD)
