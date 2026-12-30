"""Iter 2: phrase-based SMT in C++: IBM1+HMM EM alignment, grow-diag-final-and, KN 4-gram LM, stack decoder, MERT line search on an internal tune split."""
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
import subprocess, tempfile, shutil
CAT = 'machine_translation'
CPP = r'''
#include <bits/stdc++.h>
#include <parallel/algorithm>
#include <omp.h>
using namespace std; typedef unsigned long long U; typedef vector<int> V; typedef unsigned __int128 B;
static vector<V> file(const string&p){ifstream f(p);string l;vector<V>r;while(getline(f,l)){V v;istringstream s(l);int x;while(s>>x)v.push_back(x);r.push_back(v);}return r;}
static inline U mix(U h,U w){h=(h^(w+0x9E3779B97F4A7C15ULL))*0xff51afd7ed558ccdULL;return h^(h>>32);}
map<string,double> O; double opt(const char*k,double d){return O.count(k)?O[k]:d;}
template<class T>struct HT{vector<U>k;vector<T>v;size_t n=0,m=0;HT(size_t c=1024){init(c);}void init(size_t c){m=1;while(m<c)m*=2;k.assign(m,0);v.assign(m,T());n=0;}
 T*find(U x){x|=(x==0);size_t i=x&(m-1);while(k[i]){if(k[i]==x)return &v[i];i=(i+1)&(m-1);}return 0;}
 T&operator[](U x){x|=(x==0);if(n*2>m){HT o(m*2);for(size_t i=0;i<m;i++)if(k[i])o[k[i]]=v[i];*this=move(o);}size_t i=x&(m-1);while(k[i]){if(k[i]==x)return v[i];i=(i+1)&(m-1);}k[i]=x;n++;return v[i];}};
// ---------- word alignment: IBM1 then HMM, exact EM ----------
struct Lex{vector<size_t>off;vector<int>t;vector<float>p,c;};
typedef vector<vector<unsigned char>> Al; // per sentence, for each target position: source position (255 = null)
static Al align(const vector<V>&S,const vector<V>&T,int ns,Lex&L,int i1,int i2){
 size_t N=S.size();vector<U>pr;{vector<vector<U>>loc(omp_get_max_threads());
 #pragma omp parallel for schedule(dynamic,2000)
 for(size_t k=0;k<N;k++){auto&l=loc[omp_get_thread_num()];for(int t:T[k]){l.push_back(t);for(int s:S[k])l.push_back((U)s<<32|t);}
  if(l.size()>40000000){sort(l.begin(),l.end());l.erase(unique(l.begin(),l.end()),l.end());}}
 for(auto&l:loc){sort(l.begin(),l.end());l.erase(unique(l.begin(),l.end()),l.end());pr.insert(pr.end(),l.begin(),l.end());vector<U>().swap(l);}}
 __gnu_parallel::sort(pr.begin(),pr.end());pr.erase(unique(pr.begin(),pr.end()),pr.end());
 L.off.assign(ns+1,0);L.t.resize(pr.size());for(size_t i=0;i<pr.size();i++){L.off[(pr[i]>>32)+1]++;L.t[i]=(int)(pr[i]&0xffffffff);}for(int i=0;i<ns;i++)L.off[i+1]+=L.off[i];
 L.p.assign(pr.size(),1.f);L.c.assign(pr.size(),0.f);
 auto id=[&](int s,int t){return lower_bound(L.t.begin()+L.off[s],L.t.begin()+L.off[s+1],t)-L.t.begin();};
 vector<double>J(41,1./41);double p0=.15;Al A(N);
 for(int it=0;it<=i1+i2;it++){bool hmm=it>=i1,last=it==i1+i2;vector<double>JC(41,.5);fill(L.c.begin(),L.c.end(),0.f);
  #pragma omp parallel
  {vector<double>jc(41,0);
  #pragma omp for schedule(dynamic,500)
  for(size_t k=0;k<N;k++){const V&s=S[k],&t=T[k];int I=s.size(),M=t.size();if(!I||!M)continue;vector<size_t>ix(M*(I+1));vector<double>e(M*(I+1));
   for(int j=0;j<M;j++)for(int i=0;i<=I;i++){size_t q=ix[j*(I+1)+i]=id(i<I?s[i]:0,t[j]);e[j*(I+1)+i]=L.p[q]+1e-9;}
   auto add=[&](int j,int i,double g){if(g>1e-5){float&c=L.c[ix[j*(I+1)+i]];
     #pragma omp atomic
     c+=(float)g;}};
   if(!hmm){for(int j=0;j<M;j++){double z=0;for(int i=0;i<=I;i++)z+=e[j*(I+1)+i];for(int i=0;i<=I;i++)add(j,i,e[j*(I+1)+i]/z);}continue;}
   vector<double>tr(I*I),tz(I),st(I);auto jb=[&](int d){return max(-20,min(20,d))+20;};
   for(int a=0;a<I;a++){double z=0;for(int b=0;b<I;b++)z+=J[jb(b-a)];for(int b=0;b<I;b++)tr[a*I+b]=(1-p0)*J[jb(b-a)]/z;}
   {double z=0;for(int b=0;b<I;b++)z+=J[jb(b+1)];for(int b=0;b<I;b++)st[b]=J[jb(b+1)]/z;}
   int W=2*I; // state i<I: aligned to i; i>=I: null, remembering i-I
   if(last){vector<double>d(W),n(W);vector<short>bp(M*W);for(int i=0;i<I;i++){d[i]=(1-p0)*st[i]*e[i];d[I+i]=p0*st[i]*e[I];}
    for(int j=1;j<M;j++){double mx=0;for(int b=0;b<I;b++){double v=-1;int w=0;for(int a=0;a<I;a++){double x=max(d[a],d[I+a])*tr[a*I+b];if(x>v)v=x,w=d[a]>=d[I+a]?a:I+a;}n[b]=v*e[j*(I+1)+b];bp[j*W+b]=w;
      double x=max(d[b],d[I+b]);n[I+b]=x*p0*e[j*(I+1)+I];bp[j*W+I+b]=d[b]>=d[I+b]?b:I+b;mx=max(mx,max(n[b],n[I+b]));}for(auto&x:n)x/=mx+1e-300;d=n;}
    int w=max_element(d.begin(),d.end())-d.begin();A[k].resize(M);for(int j=M-1;j>=0;j--){A[k][j]=w<I?w:255;w=j?bp[j*W+w]:0;}continue;}
   vector<double>f(M*W),b(M*W);vector<double>z(M);
   for(int j=0;j<M;j++){double*F=&f[j*W];for(int i=0;i<I;i++){if(!j){F[i]=(1-p0)*st[i]*e[i];F[I+i]=p0*st[i]*e[I];}else{double*P=F-W,x=0;for(int a=0;a<I;a++)x+=(P[a]+P[I+a])*tr[a*I+i];F[i]=x*e[j*(I+1)+i];F[I+i]=(P[i]+P[I+i])*p0*e[j*(I+1)+I];}}
    double q=0;for(int i=0;i<W;i++)q+=F[i];z[j]=q+1e-300;for(int i=0;i<W;i++)F[i]/=z[j];}
   for(int i=0;i<W;i++)b[(M-1)*W+i]=1;
   for(int j=M-2;j>=0;j--){double*X=&b[j*W],*Y=X+W;for(int a=0;a<I;a++){double x=p0*e[(j+1)*(I+1)+I]*Y[I+a];for(int i=0;i<I;i++)x+=tr[a*I+i]*e[(j+1)*(I+1)+i]*Y[i];X[a]=X[I+a]=x/z[j+1];}}
   for(int j=0;j<M;j++){double nu=0;for(int i=0;i<I;i++){add(j,i,f[j*W+i]*b[j*W+i]);nu+=f[j*W+I+i]*b[j*W+I+i];}add(j,I,nu);
    if(j)for(int a=0;a<I;a++){double g=(f[(j-1)*W+a]+f[(j-1)*W+I+a])/z[j];if(g>1e-6)for(int i=0;i<I;i++)jc[jb(i-a)]+=g*tr[a*I+i]*e[j*(I+1)+i]*b[j*W+i];}}
  }
  #pragma omp critical
  for(int i=0;i<41;i++)JC[i]+=jc[i];}
  if(last)break;
  #pragma omp parallel for schedule(dynamic,1000)
  for(int s=0;s<ns;s++){double z=0,a=.01;for(size_t i=L.off[s];i<L.off[s+1];i++)z+=L.c[i]+(hmm?a:0);for(size_t i=L.off[s];i<L.off[s+1];i++)L.p[i]=(L.c[i]+(hmm?a:0))/(z+1e-9);}
  if(hmm){double z=0;for(double x:JC)z+=x;for(int i=0;i<41;i++)J[i]=JC[i]/z;}}
 return A;}
// ---------- modified Kneser-Ney LM ----------
struct LM{struct E{U suf=0,ctx=0;float c=0,p=0,b=0;unsigned char n=0;};struct Q{float p=0,b=0;};int N;HT<Q>q;float unk;
 static U st(int n){return 0x1234567ULL+0;}
 void train(const vector<V>&T,int N_,int nt){N=N_;vector<HT<E>>t(N+1);
  for(auto&s:T){V x;x.push_back(0);x.insert(x.end(),s.begin(),s.end());x.push_back(1);
   for(int i=1;i<(int)x.size();i++){U h=0,g=0,ph=0;for(int n=1;n<=N&&i-n+1>=0;n++){ph=h;h=mix(h,x[i-n+1]);if(n>1)g=mix(g,x[i-n+1]);if(n==N||i-n+1==0){auto&e=t[n][h];e.c++;e.suf=ph;e.ctx=g;e.n=n;}
     else {auto&e=t[n][h];e.suf=ph;e.ctx=g;e.n=n;}}}}
  for(int n=N;n>1;n--)for(size_t i=0;i<t[n].m;i++)if(t[n].k[i]){auto&e=t[n].v[i];E*l=t[n-1].find(e.suf);l->c++;}
  double tot=0;for(size_t i=0;i<t[1].m;i++)if(t[1].k[i])tot+=t[1].v[i].c;
  size_t sz=0;for(int n=1;n<=N;n++)sz+=t[n].n;q.init(sz*2+16);
  for(int n=1;n<=N;n++){double c[5]={0};for(size_t i=0;i<t[n].m;i++)if(t[n].k[i]&&t[n].v[i].c<=4)c[(int)t[n].v[i].c]++;double Y=c[1]/(c[1]+2*c[2]+1e-9),D[4]={0,1-2*Y*c[2]/(c[1]+1e-9),2-3*Y*c[3]/(c[2]+1e-9),3-4*Y*c[4]/(c[3]+1e-9)};for(int i=1;i<4;i++)D[i]=min(max(D[i],.1),i-.05);
   if(n==1){unk=.5*c[1]/tot/nt+1e-9;for(size_t i=0;i<t[1].m;i++)if(t[1].k[i]){auto&e=t[1].v[i];e.p=(e.c-.4*min(1.f,e.c))/tot+unk;}}
   else{HT<pair<float,float>>cx(t[n].n);for(size_t i=0;i<t[n].m;i++)if(t[n].k[i]){auto&e=t[n].v[i];auto&x=cx[e.ctx];x.first+=e.c;x.second+=D[min(3,(int)e.c)];}
    for(size_t i=0;i<t[n].m;i++)if(t[n].k[i]){auto&e=t[n].v[i];auto*x=cx.find(e.ctx);double g=x->second/x->first;E*l=t[n-1].find(e.suf);e.p=(e.c-D[min(3,(int)e.c)])/x->first+g*l->p;}
    for(size_t i=0;i<cx.m;i++)if(cx.k[i])q[cx.k[i]+n*0].b=log(cx.v[i].second/cx.v[i].first);}
   for(size_t i=0;i<t[n].m;i++)if(t[n].k[i])q[t[n].k[i]].p=log(t[n].v[i].p);}
  unk=log(unk);}
 // c: context, most recent word first
 inline float s(const int*c,int nc,int w){U h=mix(0,w);float p=unk;int m=0;Q*e=q.find(h);if(!e||e->p==0)return unk;p=e->p;m=1;for(int k=0;k<nc&&k<N-1;k++){h=mix(h,c[k]);e=q.find(h);if(!e||e->p==0)break;p=e->p;m=k+2;}
  U g=0;for(int k=0;k<nc&&k<N-1;k++){g=mix(g,c[k]);if(k+1>=m){Q*e=q.find(g);if(!e)break;p+=e->b;}}return p;}};
// ---------- phrase table ----------
const int NF=17; // 0 lm 1-4 tm 5 phrase 6 word 7 dist 8-13 lexreo 14 classLM 15 rare(singleton) 16 oov
struct Ph{V t;float f[4];float r[6];float rare;float est;float e0;};
struct Occ{U s,t;int k;unsigned char i0,i1,j0,j1,a,b;};
static U hs(const V&v,int i,int j){U h=77;for(;i<=j;i++)h=mix(h,v[i]);return h|1;}
int ML,NT,DL,BEAM,TTL;LM lm,cl;V cls;vector<double>W;bool useCl;HT<vector<Ph>>PT;
struct H{float sc,fu;int bk;const Ph*p;short s,e,gap;B cov;int c[4],k[4];float f[NF];};
struct Res{V o;float f[NF];double sc;};
static vector<Res> decode(const V&s,int nb){int n=s.size();vector<Res>R;if(!n){Res r;memset(r.f,0,sizeof r.f);r.sc=0;R.push_back(r);return R;}
 vector<vector<vector<Ph>>>op(n,vector<vector<Ph>>(ML+1));vector<vector<float>>fc(n+1,vector<float>(n+1,-1e9));
 for(int i=0;i<n;i++){for(int l=1;l<=ML&&i+l<=n;l++){auto*v=PT.find(hs(s,i,i+l-1));if(v)op[i][l]=*v;}
  if(op[i][1].empty()){Ph p;p.t={-1-i};for(auto&x:p.f)x=-1;for(auto&x:p.r)x=-1.1;p.rare=0;op[i][1].push_back(p);}
  for(int l=1;l<=ML&&i+l<=n;l++){auto&v=op[i][l];for(auto&p:v){double e=W[5]+W[6]*p.t.size()+W[15]*p.rare;for(int k=0;k<4;k++)e+=W[1+k]*p.f[k];p.e0=e;int c[4],nc=0;double q=0,qc=0;int kc[4];
     for(int w:p.t){q+=w<0?lm.unk:lm.s(c,nc,w);if(useCl){qc+=w<0?cl.unk:cl.s(kc,nc,cls[w]);}for(int z=3;z>0;z--){c[z]=c[z-1];kc[z]=kc[z-1];}c[0]=w<0?NT:w;kc[0]=w<0?0:cls[w];nc=min(nc+1,4);}
     p.est=e+W[0]*q+(useCl?W[14]*qc:0);}
    sort(v.begin(),v.end(),[](const Ph&a,const Ph&b){return a.est>b.est;});if((int)v.size()>TTL)v.resize(TTL);if(v.size())fc[i][i+l]=v[0].est;}}
 for(int l=2;l<=n;l++)for(int i=0;i+l<=n;i++)for(int m=i+1;m<i+l;m++)fc[i][i+l]=max(fc[i][i+l],fc[i][m]+fc[m][i+l]);
 vector<vector<H>>st(n+1);vector<unordered_map<U,int>>rc(n+1);H h0;memset(&h0,0,sizeof h0);h0.bk=-1;h0.p=0;h0.s=h0.e=-1;h0.gap=0;h0.cov=0;for(int k=0;k<4;k++)h0.c[k]=-9,h0.k[k]=-9;h0.c[0]=0;h0.k[0]=0;h0.fu=fc[0][n];st[0].push_back(h0);
 vector<float>th(n+1,-1e30);
 for(int m=0;m<n;m++){auto&S=st[m];vector<int>ix(S.size());iota(ix.begin(),ix.end(),0);if((int)ix.size()>BEAM){nth_element(ix.begin(),ix.begin()+BEAM,ix.end(),[&](int a,int b){return S[a].fu>S[b].fu;});ix.resize(BEAM);}
  // hypotheses are addressed as m*2^20 + index
  for(int hi:ix){for(int i=S[hi].gap;i<n&&i<=S[hi].gap+DL;i++){if(S[hi].cov>>i&1)continue;int d=i-S[hi].e-1;if(abs(d)>DL)continue;
    for(int l=1;l<=ML&&i+l<=n;l++){if(S[hi].cov>>(i+l-1)&1)break;if(i!=S[hi].gap&&i+l-S[hi].gap>DL+1)break;auto&v=op[i][l];if(v.empty())continue;
     B cv=S[hi].cov|((((B)1<<l)-1)<<i);int gap=S[hi].gap;while(gap<n&&(cv>>gap&1))gap++;double fut=0;for(int a=gap;a<n;){if(cv>>a&1){a++;continue;}int b=a;while(b<n&&!(cv>>b&1))b++;fut+=fc[a][b];a=b;}
     int o1=S[hi].e+1==i?0:(i+l==S[hi].s?1:2);auto&D=st[m+l];
     for(auto&p:v){const H&h=S[hi];double base=h.sc+p.e0+W[7]*-abs(d);base+=W[8+o1]*p.r[o1];if(h.p)base+=W[11+o1]*h.p->r[3+o1];
      if(base+fut+(p.est-p.e0)*.6<th[m+l]-0)continue;
      H g=h;g.f[5]++;g.f[6]+=p.t.size();for(int k=0;k<4;k++)g.f[1+k]+=p.f[k];g.f[15]+=p.rare;g.f[7]-=abs(d);g.f[8+o1]+=p.r[o1];if(h.p)g.f[11+o1]+=h.p->r[3+o1];
      double q=0,qc=0;for(int w:p.t){int nc=0;while(nc<4&&g.c[nc]!=-9)nc++;q+=w<0?lm.unk:lm.s(g.c,nc,w);if(useCl)qc+=w<0?cl.unk:cl.s(g.k,nc,cls[w]);for(int z=3;z>0;z--){g.c[z]=g.c[z-1];g.k[z]=g.k[z-1];}g.c[0]=w<0?NT:w;g.k[0]=w<0?0:cls[w];}
      if(m+l==n){int nc=0;while(nc<4&&g.c[nc]!=-9)nc++;q+=lm.s(g.c,nc,1);if(useCl)qc+=cl.s(g.k,nc,1);int o=i+l==n?0:2;base+=W[11+o]*p.r[3+o];g.f[11+o]+=p.r[3+o];}
      g.f[0]+=q;g.f[14]+=qc;g.sc=base+W[0]*q+W[14]*qc;g.fu=g.sc+fut;if(g.fu<th[m+l])continue;g.bk=(m<<20)|hi;g.p=&p;g.s=i;g.e=i+l-1;g.gap=gap;g.cov=cv;
      U key=mix(mix((U)cv,(U)(cv>>64)),(U)(unsigned)(i+l)*131+(W[11]!=0||W[12]!=0||W[13]!=0?i:0));for(int k=0;k<lm.N-1&&k<4;k++)key=mix(key,(unsigned)g.c[k]);if(m+l==n){key=(U)D.size()*7919+13;}
      auto z=rc[m+l].find(key);if(z!=rc[m+l].end()){if(D[z->second].sc<g.sc)D[z->second]=g;}else{rc[m+l][key]=D.size();D.push_back(g);
       if((int)D.size()%(4*BEAM)==0){vector<float>x;for(auto&y:D)x.push_back(y.fu);nth_element(x.begin(),x.begin()+BEAM,x.end(),greater<float>());th[m+l]=max(th[m+l],x[BEAM]);}}
     }}}}}
 auto&F=st[n];vector<int>ix(F.size());iota(ix.begin(),ix.end(),0);sort(ix.begin(),ix.end(),[&](int a,int b){return F[a].sc>F[b].sc;});set<V>seen;
 for(int x:ix){if((int)R.size()>=nb)break;Res r;vector<const Ph*>ps;const H*h=&F[x];memcpy(r.f,h->f,sizeof r.f);r.sc=h->sc;while(h->p){ps.push_back(h->p);h=&st[h->bk>>20][h->bk&0xfffff];}
  for(int i=ps.size()-1;i>=0;i--)r.o.insert(r.o.end(),ps[i]->t.begin(),ps[i]->t.end());if(seen.insert(r.o).second)R.push_back(r);}
 return R;}
// ---------- BLEU statistics + MERT (exact line search on accumulated n-best lists) ----------
typedef array<float,10> St;
static St stats(const V&h,const V&r){St s;s.fill(0);s[8]=h.size();s[9]=r.size();for(int n=1;n<=4;n++){map<V,int>m;for(int i=0;i+n<=(int)r.size();i++)m[V(r.begin()+i,r.begin()+i+n)]++;for(int i=0;i+n<=(int)h.size();i++){auto it=m.find(V(h.begin()+i,h.begin()+i+n));if(it!=m.end()&&it->second-->0)s[2*n-2]++;s[2*n-1]++;}}return s;}
static double bleu(const double*s){double b=0;for(int n=0;n<4;n++){if(s[2*n]<=0)return 0;b+=log(s[2*n]/s[2*n+1])/4;}return exp(b+min(0.,1-s[9]/s[8]));}
struct Cand{float f[NF];St s;};
static double mert(vector<vector<Cand>>&C,vector<double>&w,const vector<int>&free,mt19937&g){
 auto ev=[&](const vector<double>&w){double s[10]={0};for(auto&c:C){double b=-1e30;int k=0;for(size_t i=0;i<c.size();i++){double x=0;for(int d=0;d<NF;d++)x+=w[d]*c[i].f[d];if(x>b)b=x,k=i;}for(int j=0;j<10;j++)s[j]+=c[k].s[j];}return bleu(s);};
 double cur=ev(w);normal_distribution<double>nd;
 for(int rnd=0;rnd<12;rnd++){double b0=cur;vector<vector<double>>dirs;for(int d:free){vector<double>v(NF,0);v[d]=1;dirs.push_back(v);}for(int i=0;i<8;i++){vector<double>v(NF,0);for(int d:free)v[d]=nd(g)*(fabs(w[d])+.02);dirs.push_back(v);}
  vector<pair<double,double>>rs(dirs.size());
  #pragma omp parallel for schedule(dynamic,1)
  for(int q=0;q<(int)dirs.size();q++){auto&v=dirs[q];vector<pair<float,array<float,10>>>ev2;double s[10]={0};
   for(auto&c:C){vector<array<double,3>>L;for(size_t i=0;i<c.size();i++){double a=0,b=0;for(int d=0;d<NF;d++){a+=v[d]*c[i].f[d];b+=w[d]*c[i].f[d];}L.push_back({a,b,(double)i});}
    sort(L.begin(),L.end());vector<pair<double,int>>E; // upper envelope from x=-inf
    vector<array<double,3>>K;for(auto&l:L){if(K.size()&&K.back()[0]==l[0]){K.pop_back();if(E.size())E.pop_back();}double x=-1e30;while(K.size()){x=(K.back()[1]-l[1])/(l[0]-K.back()[0]);if(x<=E.back().first){K.pop_back();E.pop_back();x=-1e30;}else break;}K.push_back(l);E.push_back({K.size()==1?-1e30:x,(int)l[2]});}
    for(int j=0;j<10;j++)s[j]+=c[E[0].second].s[j];for(size_t i=1;i<E.size();i++){array<float,10>z;for(int j=0;j<10;j++)z[j]=c[E[i].second].s[j]-c[E[i-1].second].s[j];ev2.push_back({(float)E[i].first,z});}}
   sort(ev2.begin(),ev2.end(),[](auto&a,auto&b){return a.first<b.first;});double best=bleu(s),bx=ev2.size()?ev2[0].first-.1:0;
   vector<double>bl(ev2.size());for(size_t i=0;i<ev2.size();i++){for(int j=0;j<10;j++)s[j]+=ev2[i].second[j];bl[i]=bleu(s);}
   // prefer wide plateaus: score of an interval is its value averaged with its neighbours
   for(size_t i=0;i<ev2.size();i++){double z=0;int m=0;for(int o=-2;o<=2;o++)if((long)i+o>=0&&i+o<ev2.size())z+=bl[i+o],m++;z/=m;double x=i+1<ev2.size()?(ev2[i].first+ev2[i+1].first)/2:ev2[i].first+.1;if(z>best)best=z,bx=x;}
   rs[q]={best,bx};}
  int k=max_element(rs.begin(),rs.end())-rs.begin();vector<double>nw=w;for(int d=0;d<NF;d++)nw[d]+=rs[k].second*dirs[k][d];double e=ev(nw);if(e>cur){cur=e;w=nw;}else break;if(cur-b0<1e-5)break;}
 return cur;}
int main(int argc,char**argv){string d=argv[1];for(int i=2;i+1<argc;i+=2)O[argv[i]]=atof(argv[i+1]);double T0=omp_get_wtime();auto lg=[&](const char*m){fprintf(stderr,"[%.0fs] %s\n",omp_get_wtime()-T0,m);};
 auto S=file(d+"/s"),T=file(d+"/t"),X=file(d+"/e");vector<V>Y;if(O.count("tune"))Y=file(d+"/r");
 ML=opt("ml",6);DL=opt("dl",6);BEAM=opt("beam",100);TTL=opt("ttl",20);int ns=opt("ns",0);NT=opt("nt",0);bool lr=opt("lr",0);useCl=opt("cl",0);
 {ifstream f(d+"/cls");int x;while(f>>x)cls.push_back(x);cls.resize(NT+1,0);}
 {auto M=T;if(O.count("mono"))M=file(d+"/m");lm.train(M,opt("lm",4),NT);if(useCl){for(auto&s:M)for(auto&x:s)x=cls[x];cl.train(M,5,2000);}}lg("lm");
 Lex a,b;Al f,g;int i1=opt("i1",5),i2=opt("i2",5);f=align(S,T,ns,a,i1,i2);g=align(T,S,NT,b,i1,i2);lg("aligned");
 HT<char>need(1<<20);for(auto&s:X)for(int i=0;i<(int)s.size();i++)for(int l=1;l<=ML&&i+l<=(int)s.size();l++)need[hs(s,i,i+l-1)]=1;
 int NTH=omp_get_max_threads();vector<vector<Occ>>oc(NTH);vector<vector<U>>ot(NTH);
 // lexical probabilities from the symmetrised alignment
 vector<vector<pair<int,int>>>AL(S.size());HT<float>cst(1<<20);vector<float>cs(ns,0),ct(NT,0);
 #pragma omp parallel for schedule(dynamic,1000)
 for(size_t k=0;k<S.size();k++){int I=S[k].size(),J=T[k].size();if(!I||!J)continue;vector<char>u(I*J,0),A(I*J,0),si(I,0),tj(J,0);
  for(int j=0;j<J;j++)if(f[k][j]!=255)u[f[k][j]*J+j]|=1;for(int i=0;i<I;i++)if(g[k][i]!=255)u[i*J+g[k][i]]|=2;
  auto put=[&](int i,int j){A[i*J+j]=1;si[i]=1;tj[j]=1;};for(int i=0;i<I;i++)for(int j=0;j<J;j++)if(u[i*J+j]==3)put(i,j);
  bool ch=true;while(ch){ch=false;for(int i=0;i<I;i++)for(int j=0;j<J;j++)if(A[i*J+j])for(int di=-1;di<=1;di++)for(int dj=-1;dj<=1;dj++){int p=i+di,q=j+dj;if(p<0||q<0||p>=I||q>=J||A[p*J+q]||!u[p*J+q])continue;if(!si[p]||!tj[q]){put(p,q);ch=true;}}}
  for(int z=1;z<=2;z++)for(int i=0;i<I;i++)for(int j=0;j<J;j++)if((u[i*J+j]&z)&&!si[i]&&!tj[j])put(i,j);
  for(int i=0;i<I;i++)for(int j=0;j<J;j++)if(A[i*J+j])AL[k].push_back({i,j});}
 for(size_t k=0;k<S.size();k++){vector<char>x(S[k].size(),0),y(T[k].size(),0);for(auto&p:AL[k]){int s=S[k][p.first],t=T[k][p.second];cst[mix(mix(5,s),t)]++;cs[s]++;ct[t]++;x[p.first]=y[p.second]=1;}
  for(size_t i=0;i<x.size();i++)if(!x[i]){cst[mix(mix(5,S[k][i]),0)]++;cs[S[k][i]]++;ct[0]++;}for(size_t j=0;j<y.size();j++)if(!y[j]){cst[mix(mix(5,0),T[k][j])]++;ct[T[k][j]]++;cs[0]++;}}
 #pragma omp parallel for schedule(dynamic,1000)
 for(size_t k=0;k<S.size();k++){int I=S[k].size(),J=T[k].size();if(!I||!J)continue;int z=omp_get_thread_num();vector<int>lo(I,99999),hi(I,-1),slo(J,99999),shi(J,-1);vector<char>M((I+2)*(J+2),0);
  for(auto&p:AL[k]){int i=p.first,j=p.second;lo[i]=min(lo[i],j);hi[i]=max(hi[i],j);slo[j]=min(slo[j],i);shi[j]=max(shi[j],i);M[(i+1)*(J+2)+j+1]=1;}M[0]=1;M[(I+1)*(J+2)+J+1]=1;
  vector<U>sh(ML);
  for(int i=0;i<I;i++){int l=99999,h=-1;for(int e=i;e<I&&e<i+ML;e++){l=min(l,lo[e]);h=max(h,hi[e]);if(h<0||h-l>=ML+1)continue;bool ok=true;for(int j=l;j<=h&&ok;j++)if(shi[j]>=0&&(slo[j]<i||shi[j]>e))ok=false;if(!ok)continue;U s=hs(S[k],i,e);bool nd=need.find(s);
    for(int a=l;a>=0&&h-a<=ML;a--){if(a<l&&shi[a]>=0)break;for(int b=h;b<J&&b-a<=ML;b++){if(b>h&&shi[b]>=0)break;U t=hs(T[k],a,b);ot[z].push_back(t);if(nd){Occ o;o.s=s;o.t=t;o.k=k;o.i0=i;o.i1=e;o.j0=a;o.j1=b;auto m=[&](int i,int j){return M[(i+1)*(J+2)+j+1];};
      o.a=m(i-1,a-1)?0:m(e+1,a-1)?1:2;o.b=m(e+1,b+1)?0:m(i-1,b+1)?1:2;oc[z].push_back(o);}}}}}}
 lg("extracted");vector<Occ>A;for(auto&v:oc){A.insert(A.end(),v.begin(),v.end());vector<Occ>().swap(v);}__gnu_parallel::sort(A.begin(),A.end(),[](const Occ&a,const Occ&b){return a.s!=b.s?a.s<b.s:a.t!=b.t?a.t<b.t:a.k<b.k;});
 HT<float>tc(1<<20);for(size_t i=0;i<A.size();i++)if(!i||A[i].s!=A[i-1].s||A[i].t!=A[i-1].t)tc[A[i].t]=0;for(auto&v:ot){for(U t:v){float*x=tc.find(t);if(x)++*x;}vector<U>().swap(v);}
 double glob[6]={1,1,1,1,1,1};double n1=0,n2=0;for(size_t i=0;i<A.size();){size_t j=i;while(j<A.size()&&A[j].s==A[i].s&&A[j].t==A[i].t){glob[A[j].a]++;glob[3+A[j].b]++;j++;}if(j-i==1)n1++;if(j-i==2)n2++;i=j;}
 double DC=n1/(n1+2*n2+1);double g1=glob[0]+glob[1]+glob[2],g2=glob[3]+glob[4]+glob[5];
 auto lx=[&](int s,int t,bool inv){float*c=cst.find(mix(mix(5,s),t));return ((c?*c:0)+1e-4)/((inv?ct[t]:cs[s])+1.);};
 for(size_t i=0;i<A.size();){size_t j=i;while(j<A.size()&&A[j].s==A[i].s)j++;vector<Ph>&P=PT[A[i].s];
  for(size_t x=i;x<j;){size_t y=x;double r[6]={0},bl=-1e9,bi=-1e9;const Occ&o=A[x];while(y<j&&A[y].t==A[x].t){r[A[y].a]++;r[3+A[y].b]++;
     if(y-x<4){const Occ&q=A[y];auto&s=S[q.k],&t=T[q.k];double l1=0,l2=0;for(int b=q.j0;b<=q.j1;b++){double z=0;int m=0;for(auto&p:AL[q.k])if(p.second==b)z+=lx(s[p.first],t[b],0),m++;l1+=log(m?z/m:lx(0,t[b],0));}
      for(int a=q.i0;a<=q.i1;a++){double z=0;int m=0;for(auto&p:AL[q.k])if(p.first==a)z+=lx(s[a],t[p.second],1),m++;l2+=log(m?z/m:lx(s[a],0,1));}bl=max(bl,l1);bi=max(bi,l2);}y++;}
   Ph p;p.t=V(T[o.k].begin()+o.j0,T[o.k].begin()+o.j1+1);double n=y-x,Cs=j-i,Ct=*tc.find(o.t);p.f[0]=log((n-DC*.9)/Cs);p.f[1]=log((n-DC*.9)/Ct);p.f[2]=bl;p.f[3]=bi;p.rare=n==1;
   for(int z=0;z<3;z++){p.r[z]=log((r[z]+4*glob[z]/g1)/(n+4));p.r[3+z]=log((r[3+z]+4*glob[3+z]/g2)/(n+4));}P.push_back(p);x=y;}
  if(P.size()>60){partial_sort(P.begin(),P.begin()+60,P.end(),[](const Ph&a,const Ph&b){return a.f[0]+.3*a.f[1]+.3*a.f[2]>b.f[0]+.3*b.f[1]+.3*b.f[2];});P.resize(60);}i=j;}
 fprintf(stderr,"pairs %zu src %zu D %.2f\n",A.size(),PT.n,DC);vector<Occ>().swap(A);lg("table");
 W={.5,.2,.15,.1,.1,.1,-.3+.4,.2,0,0,0,0,0,0,0,0,0};if(lr)for(int k=8;k<14;k++)W[k]=.08;if(useCl)W[14]=.1;
 {ifstream f(d+"/w");double x;for(int i=0;i<NF&&f>>x;i++)W[i]=x;}
 if(O.count("tune")){vector<vector<Cand>>C(X.size());vector<set<V>>sn(X.size());mt19937 g(1);vector<int>fr={0,1,2,3,4,5,6,7,15};if(lr)for(int k=8;k<14;k++)fr.push_back(k);if(useCl)fr.push_back(14);vector<double>bw=W;double bb=-1;
  for(int it=0;it<=(int)O["tune"];it++){double s[10]={0};
   #pragma omp parallel for schedule(dynamic,4)
   for(size_t i=0;i<X.size();i++){auto R=decode(X[i],100);St z=stats(R[0].o,Y[i]);
    #pragma omp critical
    for(int j=0;j<10;j++)s[j]+=z[j];for(auto&r:R)if(sn[i].insert(r.o).second){Cand c;memcpy(c.f,r.f,sizeof c.f);c.s=stats(r.o,Y[i]);C[i].push_back(c);}}
   double b=bleu(s);if(b>bb)bb=b,bw=W;fprintf(stderr,"[%.0fs] tune %d dev-bleu %.4f len %.3f w",omp_get_wtime()-T0,it,b,s[8]/s[9]);for(double x:W)fprintf(stderr," %.3f",x);fprintf(stderr,"\n");
   if(it==(int)O["tune"])break;vector<double>best=W;double bs=mert(C,best,fr,g);for(int r=0;r<6;r++){auto w=r%2?bw:W;normal_distribution<double>nd;for(int k:fr)w[k]+=nd(g)*.5*(fabs(w[k])+.03);double x=mert(C,w,fr,g);if(x>bs+1e-4)bs=x,best=w;}
   double z=0;for(double x:best)z+=fabs(x);for(int k=0;k<NF;k++)W[k]=best[k]/z*1.5;}
  ofstream f(d+"/w");for(double x:bw)f<<x<<" ";f.close();W=bw;}
 int nb=opt("nbest",1);vector<vector<Res>>R(X.size());
 #pragma omp parallel for schedule(dynamic,4)
 for(size_t i=0;i<X.size();i++)R[i]=decode(X[i],nb);
 ofstream o(d+"/o");for(size_t i=0;i<X.size();i++)for(auto&r:R[i]){o<<i<<" "<<r.sc;for(int w:r.o)o<<" "<<w;o<<"\n";}lg("decoded");}
'''
CFG = dict(ml=6, dl=6, lm=4, beam=100, lr=0, cl=0)
TK = re.compile(r"\w+|[^\w\s]")
J = '\uffed'
def ttok(s):  # reversible tokenisation: J marks "no space on this side"
    o, e = [], None
    for m in TK.finditer(s):
        w = m.group(); g = e is not None and m.start() == e
        if g and w[0].isalnum() and not o[-1].strip(J).isalnum(): o[-1] += J
        elif g: w = J + w
        o.append(w); e = m.end()
    return o
def detok(t): return ' '.join(t).replace(' ' + J, '').replace(J + ' ', '').replace(J, '')
def pairs(ds):
    if ds == 'multi30k_en_de': return [[(r['en'], r['de']) for r in load(CAT, ds, s)] for s in ('train', 'test')]
    l = ds[-2:]; R = lambda s: [(r['translation']['en'], r['translation'][l]) for r in load(CAT, ds, s)]
    if ds == 'iwslt2017_en_de': return R('train'), R('test')
    a = R('train'); ix = json.load(open(f'{ROOT}/benchmark/{CAT}/{ds}/split_indices.json'))
    return [a[i] for i in ix['train']], [a[i] for i in ix['test']]

class SMT:
    def __init__(s, tr):
        s.D = tempfile.mkdtemp(); open(s.D + '/m.cpp', 'w').write(CPP)
        subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-w', '-o', s.D + '/m', s.D + '/m.cpp'])
        s.T = [(TK.findall(a), ttok(b)) for a, b in tr]; s.case = collections.Counter(w for _, b in s.T for w in b[1:])
        s.first = sum(b[:1].isupper() for _, b in tr) / len(tr) > .5
    def tc(s, b):  # truecase the first word
        if b and s.case[b[0][:1].lower() + b[0][1:]] > s.case[b[0]]: b = [b[0][:1].lower() + b[0][1:]] + b[1:]
        return b
    def run(s, P, src, ref=None, w=None, quiet=False, **o):
        """Train on token pairs P, translate src; with ref: tune the weights on (src, ref) first."""
        sv, tv = {'<null>': 0}, {'<s>': 0, '</s>': 1}; enc = lambda t, v: ' '.join(str(v.setdefault(x, len(v))) for x in t) + '\n'
        P = [(a, b) for a, b in P if 0 < len(a) <= 90 and 0 < len(b) <= 90 and len(a) < 4 * len(b) + 6 and len(b) < 4 * len(a) + 6]
        L = src; C, own = [], []
        for i, a in enumerate(L):      # over-long inputs are cut at punctuation
            while len(a) > 90:
                c = max([k + 1 for k in range(30, 90) if a[k] in ',;.:!?'] or [90]); C.append(a[:c]); own.append(i); a = a[c:]
            C.append(a); own.append(i)
        with open(s.D + '/s', 'w') as f: f.writelines(enc([x.lower() for x in a], sv) for a, _ in P)
        with open(s.D + '/t', 'w') as f: f.writelines(enc(s.tc(b), tv) for _, b in P)
        with open(s.D + '/e', 'w') as f: f.writelines(enc([x.lower() for x in a], sv) for a in C)
        if ref: open(s.D + '/r', 'w').writelines(enc(s.tc(b), tv) for b in ref)
        open(s.D + '/cls', 'w').write('')
        if w: open(s.D + '/w', 'w').write(w)
        elif os.path.exists(s.D + '/w'): os.remove(s.D + '/w')
        c = {**CFG, **o, 'ns': len(sv), 'nt': len(tv) + 1}
        subprocess.check_call([s.D + '/m', s.D] + [str(x) for kv in c.items() for x in kv], stderr=None)
        ti = {i: x for x, i in tv.items()}; out = [[] for _ in src]
        for l in open(s.D + '/o'):
            l = l.split(); k = int(l[0]); out[own[k]] += [ti[int(x)] if int(x) >= 0 else C[k][-int(x) - 1] for x in l[2:]]
        def fin(t):
            h = detok(t); return h[:1].upper() + h[1:] if s.first else h
        return [fin(t) for t in out], open(s.D + '/w').read() if os.path.exists(s.D + '/w') else ''

def main(ds, dev):
    import sacrebleu
    t0 = time.time(); tr, te = pairs(ds); ix = list(range(len(tr))); random.Random(1).shuffle(ix); nt = 1000 if ds[0] == 'm' else 700
    if dev: ix = ix[:int(os.environ.get('NTR', 40000))]
    m = SMT(tr); short = [i for i in ix[:3 * nt] if 0 < len(m.T[i][0]) <= 50 and 0 < len(m.T[i][1])]; tune = short[:nt]; st = set(tune); ix = tune + [i for i in ix if i not in st]
    hold = ix[nt:nt + 1000] if dev else []; sub = [m.T[i] for i in ix[nt + len(hold):]]
    _, w = m.run(sub, [m.T[i][0] for i in tune], [m.T[i][1] for i in tune], tune=5)
    if dev:
        h, _ = m.run(sub, [m.T[i][0] for i in hold], w=w); r = [tr[i][1] for i in hold]
        print('DEV', ds, len(sub), sacrebleu.corpus_bleu(h, [r]).score, round(time.time() - t0), flush=True)
    else:
        h, _ = m.run(m.T, [TK.findall(a) for a, _ in te], w=w, beam=200); r = [b for _, b in te]
        save(2, CAT, ds, 'Phrase-based SMT: HMM EM alignment, KN 4-gram LM, beam stack decoder, MERT on internal split', 'test', len(tr), len(te),
             {'bleu': sacrebleu.corpus_bleu(h, [r]).score, 'chrf': sacrebleu.corpus_chrf(h, [r]).score}, t0)
    shutil.rmtree(m.D)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['multi30k_en_de', 'iwslt2017_en_de', 'opus_books_en_fr']: main(d, '--dev' in sys.argv)
