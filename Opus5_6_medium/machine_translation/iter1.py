"""Iter 1: IBM Model 1 (EM) word translation + bigram LM, monotone beam search (C++ core)."""
import os, sys, json, time, re, math, random, collections
ROOT = '/path/to/heuristic-nlp'
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(cat, ds, split):
    with open(f'{ROOT}/benchmark/{cat}/{ds}/{split}.jsonl', encoding='utf-8') as f:
        return [json.loads(l) for l in f]

def save(it, cat, ds, method, split, ntr, nev, metrics, t0):
    r = dict(iteration=it, category=cat, dataset=ds, method=method, eval_split=split, num_train=ntr,
             num_eval=nev, metrics={k: round(float(v), 5) for k, v in metrics.items()}, elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(f'{OUT}/results/iter{it}', exist_ok=True)
    json.dump(r, open(f'{OUT}/results/iter{it}/{cat}__{ds}.json', 'w'), indent=2)
    print('RESULT', it, ds, r['metrics'], r['elapsed_sec'], flush=True)
import subprocess, tempfile, sacrebleu
CAT = 'machine_translation'
CPP = r'''
#include <bits/stdc++.h>
using namespace std; typedef vector<int> V; typedef unsigned long long U;
static V rd(const string&l){V v;istringstream s(l);int x;while(s>>x)v.push_back(x);return v;}
static vector<V> file(string p){ifstream f(p);string l;vector<V>r;while(getline(f,l))r.push_back(rd(l));return r;}
int main(int c,char**a){string d=a[1];auto S=file(d+"/s"),T=file(d+"/t"),E=file(d+"/e");int nt=atoi(a[2]);
 int ns=0;for(auto&s:S)for(int x:s)ns=max(ns,x+1);for(auto&s:E)for(int x:s)ns=max(ns,x+1);
 vector<unordered_map<int,float>>P(ns);for(auto&s:S)s.push_back(0);
 for(int it=0;it<6;it++){vector<unordered_map<int,float>>N(ns);
  for(size_t k=0;k<S.size();k++)for(int t:T[k]){double z=0;for(int s:S[k])z+=it?P[s][t]:1.;for(int s:S[k]){float p=(it?P[s][t]:1.)/z;if(p>1e-6)N[s][t]+=p;}}
  for(auto&m:N){double z=0;for(auto&x:m)z+=x.second;for(auto&x:m)x.second/=z;}P.swap(N);}
 vector<vector<pair<int,float>>>B(ns);for(int s=0;s<ns;s++){vector<pair<int,float>>v(P[s].begin(),P[s].end());sort(v.begin(),v.end(),[](auto&x,auto&y){return x.second>y.second;});if(v.size()>10)v.resize(10);B[s]=v;}
 unordered_map<U,float>bi;vector<float>u(nt,.1),h(nt,.1),ty(nt,0);double tot=0;
 for(auto&t:T){int p=0;for(size_t i=0;i<=t.size();i++){int w=i<t.size()?t[i]:0;if(!bi[(U)p*nt+w]++)ty[p]++;h[p]++;u[w]++;tot++;p=w;}}
 auto lm=[&](int p,int w){auto i=bi.find((U)p*nt+w);double l=(h[p])/(h[p]+ty[p]+1);return log(l*(i==bi.end()?0:i->second/h[p])+(1-l)*u[w]/tot+1e-9);};
 struct H{double s;int l;V o;};
 for(auto&e:E){vector<H>b{{0,0,{}}};for(int s:e){vector<H>n;auto&O=B[s];
   for(auto&x:b){if(O.empty()){H y=x;y.o.push_back(-s);n.push_back(y);continue;}
    for(auto&q:O)if(q.second>.01){H y=x;y.s+=log(q.second)+lm(x.l,q.first)+1.5;y.l=q.first;y.o.push_back(q.first);n.push_back(y);}
    if(n.empty()){n.push_back(x);}}
   sort(n.begin(),n.end(),[](auto&x,auto&y){return x.s>y.s;});vector<H>k;set<int>z;for(auto&x:n)if(k.size()<20&&z.insert(x.l).second)k.push_back(x);b=k;}
  for(auto&x:b)x.s+=lm(x.l,0);auto&r=*max_element(b.begin(),b.end(),[](auto&x,auto&y){return x.s<y.s;});for(int w:r.o)printf("%d ",w);puts("");}}
'''
TK = re.compile(r"\w+|[^\w\s]")
def ttok(s):  # reversible tokenisation: U+FFED marks "no space on this side"
    o, e = [], None
    for m in TK.finditer(s):
        w = m.group(); g = e is not None and m.start() == e
        if g and w[0].isalnum() and not o[-1].strip('\uffed').isalnum(): o[-1] += '\uffed'
        elif g: w = '\uffed' + w
        o.append(w); e = m.end()
    return o
def detok(t): return ' '.join(t).replace(' \uffed', '').replace('\uffed ', '').replace('\uffed', '')

def pairs(ds):
    if ds == 'multi30k_en_de': return [[(r['en'], r['de']) for r in load(CAT, ds, s)] for s in ('train', 'test')]
    l = ds[-2:]; R = lambda s: [(r['translation']['en'], r['translation'][l]) for r in load(CAT, ds, s)]
    if ds == 'iwslt2017_en_de': return R('train'), R('test')
    a = R('train'); ix = json.load(open(f'{ROOT}/benchmark/{CAT}/{ds}/split_indices.json'))
    return [a[i] for i in ix['train']], [a[i] for i in ix['test']]

def main(ds):
    t0 = time.time(); tr, te = pairs(ds); D = tempfile.mkdtemp()
    sv, tv, sn = {'<n>': 0}, {'<s>': 0}, {}
    def enc(t, v): return ' '.join(str(v.setdefault(w, len(v))) for w in t)
    with open(D + '/s', 'w') as f, open(D + '/t', 'w') as g:
        for a, b in tr:
            a, b = TK.findall(a.lower()), ttok(b)
            if 0 < len(a) <= 80 and 0 < len(b) <= 80: f.write(enc(a, sv) + '\n'); g.write(enc(b, tv) + '\n')
    with open(D + '/e', 'w') as f:
        for a, _ in te: f.write(enc(TK.findall(a.lower()), sv) + '\n')
    open(D + '/m.cpp', 'w').write(CPP); subprocess.check_call(['g++', '-O3', '-march=native', '-o', D + '/m', D + '/m.cpp'])
    o = subprocess.run([D + '/m', D, str(len(tv))], capture_output=True, text=True, check=True).stdout.split('\n')[:len(te)]
    ti, si = {i: w for w, i in tv.items()}, {i: w for w, i in sv.items()}
    hyp = [detok([ti[int(x)] if int(x) >= 0 else si[-int(x)] for x in l.split()]) for l in o]; ref = [b for _, b in te]
    hyp = [h[:1].upper() + h[1:] for h in hyp]
    save(1, CAT, ds, 'IBM Model 1 EM + interpolated bigram LM, monotone word beam search', 'test', len(tr), len(te),
         {'bleu': sacrebleu.corpus_bleu(hyp, [ref]).score, 'chrf': sacrebleu.corpus_chrf(hyp, [ref]).score}, t0)

for d in sys.argv[1:] or ['multi30k_en_de', 'iwslt2017_en_de', 'opus_books_en_fr']:
    main(d)
