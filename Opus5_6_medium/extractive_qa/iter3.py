"""Iter 3: iter-2 span ranker + learned question/passage word association, clause features, hard-negative second forest, expected-F1 (MBR) span choice, regression-based abstention."""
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iter2 as I2
import subprocess, tempfile, shutil, numpy as np
from multiprocessing import Pool
from sklearn.ensemble import ExtraTreesRegressor
CAT = 'extractive_qa'
CPP = r'''
#include <bits/stdc++.h>
#include <omp.h>
using namespace std; typedef unsigned long long U; typedef vector<int> V;
map<string,double> O; double opt(const char*k,double d){return O.count(k)?O[k]:d;}
static inline U mix(U h,U w){h=(h^(w+0x9E3779B97F4A7C15ULL))*0xff51afd7ed558ccdULL;return h^(h>>32);}
template<class T>struct HT{vector<U>k;vector<T>v;size_t n=0,m=0;HT(size_t c=1024){m=1;while(m<c)m*=2;k.assign(m,0);v.assign(m,T());}
 const T*find(U x)const{x|=(x==0);size_t i=x&(m-1);while(k[i]){if(k[i]==x)return &v[i];i=(i+1)&(m-1);}return 0;}
 T&operator[](U x){x|=(x==0);if(n*2>m){HT o(m*2);for(size_t i=0;i<m;i++)if(k[i])o[k[i]]=v[i];*this=move(o);}size_t i=x&(m-1);while(k[i]){if(k[i]==x)return v[i];i=(i+1)&(m-1);}k[i]=x;n++;return v[i];}};
// ---------- vocabulary ----------
struct W{int low,stem,suf;char sh;bool stop,punct,cap,dig;int lowlen;};
unordered_map<string,int> ID;vector<string> NM;vector<W> VW;
static set<string> STOP;
static string stemf(string w){for(const char*x:{"ing","ies","ied","ed","es","s","ly"}){size_t l=strlen(x);if(w.size()>=l+3&&w.compare(w.size()-l,l,x)==0){w.resize(w.size()-l);break;}}if(w.size()>3&&(w.back()=='e'||w.back()=='y'||w.back()=='i'||w.back()==w[w.size()-2]))w.pop_back();return w;}
static int intern(const string&s){auto it=ID.find(s);if(it!=ID.end())return it->second;int id=NM.size();ID[s]=id;NM.push_back(s);VW.push_back(W());string l=s;for(auto&c:l)c=tolower((unsigned char)c);W w;w.low=l==s?id:intern(l);string st=stemf(l);w.stem=st==s?id:intern(st);
 w.suf=l.size()>3?intern("~"+l.substr(l.size()-3)):w.low;unsigned char c=s[0];w.dig=isdigit(c);w.cap=isupper(c)||c==0xc3;w.punct=!(isalnum(c)||c>=0x80||c=='_');w.stop=STOP.count(l);w.lowlen=l.size();
 bool ad=true,up=true;for(unsigned char x:s){if(!isdigit(x))ad=false;if(!isupper(x))up=false;}int v=ad?atoi(s.c_str()):0;w.sh=ad?(s.size()==4&&v>=1000&&v<2100?'Y':s.size()<=2?'n':'N'):w.dig?'D':up&&s.size()>1?'U':w.cap?'C':w.punct?'p':'l';VW[id]=w;return id;}
struct Ctx{V t,sid;int fold;int ns;V sb;};struct Qn{int c;V t;vector<pair<int,int>>g;int id;U k[4];int ty;int wh;int foc;bool imp;};
vector<Ctx>CX;vector<Qn>Q;vector<float>idf;
static V toks(const string&l){V v;istringstream s(l);string w;while(s>>w)v.push_back(intern(w));return v;}
const char*WH[]={"who","whom","whose","when","where","why","how","which","what"};
static void ana(Qn&q){int n=q.t.size();q.wh=-1;q.ty=9;for(int i=0;i<n&&q.wh<0;i++)for(int k=0;k<9;k++)if(NM[VW[q.t[i]].low]==WH[k]){q.wh=i;q.ty=k<3?(k==2?2:0):k;break;}
 int w=q.wh<0?0:q.wh;auto L=[&](int i){return i<n?VW[q.t[i]].low:0;};q.foc=0;for(int i=w+1;i<n;i++)if(!VW[q.t[i]].stop&&!VW[q.t[i]].punct){q.foc=VW[q.t[i]].stem;break;}
 bool direct=w+1<n&&!VW[q.t[w+1]].stop;if(q.ty==6&&w+1<n&&(NM[L(w+1)]=="many"||NM[L(w+1)]=="much"))q.ty=1,direct=true;
 q.k[0]=mix(11,q.ty);q.k[1]=mix(mix(12,q.wh<0?0:L(w)),L(w+1));q.k[2]=mix(mix(13,L(w+1)),L(w+2));q.k[3]=mix(mix(14,direct||q.ty>=7?1:q.ty),q.foc);}
static bool rd(string p,int nf,bool tr){ifstream f(p);if(!f)return false;string l;while(getline(f,l)){if(l[0]=='C'){Ctx c;size_t a=l.find('\t'),b=l.find('\t',a+1);c.fold=tr?atoi(l.c_str()+1)%nf:-1;V s;{istringstream x(l.substr(a+1,b-a-1));int y;while(x>>y)c.sid.push_back(y);}c.t=toks(l.substr(b+1));c.ns=c.sid.size()?c.sid.back()+1:0;CX.push_back(c);}
  else{Qn q;q.c=CX.size()-1;q.id=atoi(l.c_str()+1);size_t a=l.find('\t'),b=l.find('\t',a+1);istringstream x(l.substr(a+1,b-a-1));int i,j;while(x>>i>>j)q.g.push_back({i,j});q.imp=q.g.empty();q.t=toks(l.substr(b+1));ana(q);Q.push_back(q);}}return true;}
// ---------- candidate spans ----------
int ML=10;static set<int> BF,BL;
static bool okF(int w){const W&x=VW[w];if(BF.count(x.low))return false;return !x.punct||NM[w]=="$"||NM[w]=="\""||NM[w]=="\xC2\xA3"||NM[w]=="\xE2\x82\xAC";}
static bool okL(int w){const W&x=VW[w];if(BL.count(x.low))return false;return !x.punct||NM[w]=="%"||NM[w]=="\""||NM[w]==")";}
template<class F>static void cands(const Ctx&c,F f){int n=c.t.size();for(int i=0;i<n;i++)if(okF(c.t[i]))for(int j=i;j<n&&j<i+ML&&c.sid[j]==c.sid[i];j++)if(okL(c.t[j]))f(i,j);}
// ---------- fold-excluded count tables ----------
struct F4{float a[5]={0,0,0,0,0};};HT<F4>AT(1<<22),BT(1<<22);F4 AN,BN;
static int evs(const Ctx&c,int i,int j,U*e){int n=0,L=j-i+1;U h=3;for(int k=i;k<=j&&k<i+6;k++){const W&w=VW[c.t[k]];h=mix(h,w.stop||w.punct?w.low+100:w.sh);}h=mix(h,min(L,7));e[n++]=h;
 const W&f=VW[c.t[i]],&l=VW[c.t[j]];e[n++]=mix(4,f.low);e[n++]=mix(5,l.stem);e[n++]=mix(mix(6,l.suf),l.sh);e[n++]=mix(7,min(L,9));e[n++]=mix(mix(8,i?VW[c.t[i-1]].low:0),f.sh);e[n++]=mix(mix(9,j+1<(int)c.t.size()?VW[c.t[j+1]].low:0),l.sh);
 e[n++]=mix(mix(10,f.sh),l.sh);return n;}
const int NE=8;
static void addt(HT<F4>&T,U k,int f,float w){auto&x=T[k];x.a[4]+=w;if(f>=0)x.a[f]+=w;}
static inline float gt(const HT<F4>&T,U k,int f){auto*x=T.find(k);return x?x->a[4]-(f>=0?x->a[f]:0):0;}
// question word ~ passage word association (IBM1-style co-occurrence with the answer sentence)
HT<F4>AS(1<<22),SW(1<<20),QW(1<<18);F4 SN;
static void uniq(const V&t,int a,int b,V&o){set<int>s;for(int i=a;i<b;i++){const W&w=VW[t[i]];if(!w.stop&&!w.punct)s.insert(w.stem);}o.assign(s.begin(),s.end());}
static void assoc(int ntr){for(int q=0;q<ntr;q++){auto&x=Q[q];if(x.g.empty())continue;auto&c=CX[x.c];int s=c.sid[x.g[0].first],a=0,b=c.t.size();while(c.sid[a]<s)a++;while(c.sid[b-1]>s)b--;V u,v;uniq(x.t,0,x.t.size(),u);uniq(c.t,a,b,v);SN.a[4]++;SN.a[c.fold]++;for(int w:v)addt(SW,w+1,c.fold,1);for(int w:u){addt(QW,w+1,c.fold,1);for(int z:v)if(z!=w)addt(AS,mix(mix(31,w),z),c.fold,1);}}}
static void build(int ntr){assoc(ntr);for(int q=0;q<ntr;q++){auto&x=Q[q];if(x.g.empty())continue;auto&c=CX[x.c];int i=x.g[0].first,j=x.g[0].second;U e[16];int n=evs(c,i,j,e);AN.a[4]++;AN.a[c.fold]++;for(int k=0;k<n;k++){addt(AT,e[k],c.fold,1);for(int z=0;z<4;z++)addt(AT,mix(e[k],x.k[z]),c.fold,1);}for(int z=0;z<4;z++)addt(AT,x.k[z],c.fold,1);
   for(int t=i;t<=j;t++){const W&w=VW[c.t[t]];if(!w.stop)for(int z=1;z<4;z++)addt(AT,mix(mix(21,w.stem),x.k[z]),c.fold,1);}}
 mt19937 g(5);for(size_t ci=0;ci<CX.size();ci++){auto&c=CX[ci];if(c.fold<0)continue;cands(c,[&](int i,int j){if(g()%4)return;U e[16];int n=evs(c,i,j,e);BN.a[4]++;BN.a[c.fold]++;for(int k=0;k<n;k++)addt(BT,e[k],c.fold,1);});}}
// ---------- features ----------
struct QC{vector<float>so,am,m,L,R,L2,R2,ss,s2,sb;vector<int>rk;V occ;float tot;vector<char>inq;int nq;vector<int>qp;float mxs;};
static void prep(const Qn&q,QC&z){const Ctx&c=CX[q.c];int n=c.t.size();unordered_map<int,int>qs;int m=q.t.size();z.tot=1e-6;for(int i=0;i<m;i++){const W&w=VW[q.t[i]];if(!w.stop&&!w.punct&&!qs.count(w.stem)){qs[w.stem]=i;z.tot+=idf[w.stem];}}z.nq=qs.size();
 z.m.assign(n,0);z.inq.assign(n,0);z.qp.assign(n,-1);z.ss.assign(c.ns,0);z.sb=z.ss;set<pair<int,int>>seen;set<U>qb;for(int i=0;i+1<m;i++)qb.insert(mix(VW[q.t[i]].stem,VW[q.t[i+1]].stem));
 for(int i=0;i<n;i++){auto it=qs.find(VW[c.t[i]].stem);if(it!=qs.end()){z.inq[i]=1;z.qp[i]=it->second;z.m[i]=idf[it->first];if(seen.insert({c.sid[i],it->first}).second)z.ss[c.sid[i]]+=z.m[i];}
  if(i+1<n&&qb.count(mix(VW[c.t[i]].stem,VW[c.t[i+1]].stem)))z.sb[c.sid[i]]+=.5*(idf[VW[c.t[i]].stem]+idf[VW[c.t[i+1]].stem]);}
 z.L.assign(n+1,0);z.R=z.L;z.L2=z.L;z.R2=z.L;for(int i=1;i<n;i++){bool s=c.sid[i]==c.sid[i-1];z.L[i]=(z.L[i-1]+z.m[i-1])*.7*(s?1:.3);z.L2[i]=(z.L2[i-1]+z.m[i-1])*.92*(s?1:.3);}
 for(int i=n-2;i>=0;i--){bool s=c.sid[i]==c.sid[i+1];z.R[i]=(z.R[i+1]+z.m[i+1])*.7*(s?1:.3);z.R2[i]=(z.R2[i+1]+z.m[i+1])*.92*(s?1:.3);}
 z.so.assign(c.ns,0);z.am.assign(n,0);{V u;uniq(q.t,0,m,u);int fd=c.fold;float N=SN.a[4]-(fd>=0?SN.a[fd]:0)+1;vector<map<int,char>>has(c.ns);for(int i=0;i<n;i++)has[c.sid[i]][VW[c.t[i]].stem]=1;for(int w:u){float nq=gt(QW,w+1,fd);if(nq<5)continue;vector<float>bs(c.ns,0);for(int i=0;i<n;i++){const W&y=VW[c.t[i]];if(y.stop||y.punct||has[c.sid[i]].count(w))continue;float k=gt(AS,mix(mix(31,w),y.stem),fd);if(k<3)continue;float p=(k-1)/(nq+3),b=(gt(SW,y.stem+1,fd)+1)/N,l=log(p/b)*min(1.f,k/8);if(l>1){l=min(l/6,1.f)*idf[w];bs[c.sid[i]]=max(bs[c.sid[i]],l);z.am[i]=max(z.am[i],l);}}for(int s=0;s<c.ns;s++)z.so[s]+=bs[s];}}
 z.rk.assign(c.ns,0);z.mxs=0;for(int a=0;a<c.ns;a++){z.mxs=max(z.mxs,z.ss[a]);for(int b=0;b<c.ns;b++)z.rk[a]+=z.ss[b]>z.ss[a];}}
static int feat(const Qn&q,const QC&z,int i,int j,float*f){const Ctx&c=CX[q.c];int n=0,N=c.t.size(),L=j-i+1,s=c.sid[i],fd=c.fold;const W&a=VW[c.t[i]],&b=VW[c.t[j]];
 U e[16];int ne=evs(c,i,j,e);float an=gt(AT,0,-1),sum=0;an=AN.a[4]-(fd>=0?AN.a[fd]:0);float bn=BN.a[4]-(fd>=0?BN.a[fd]:0);float kc[4];for(int k=0;k<4;k++)kc[k]=gt(AT,q.k[k],fd);
 for(int k=0;k<ne;k++){float pb=(gt(BT,e[k],fd)+.5)/(bn+50),p=(gt(AT,e[k],fd)+5*pb)/(an+5),lb=log(pb);float g=log(p)-lb;if(k==5||k==6||k==4)f[n++]=g;p=(gt(AT,mix(e[k],q.k[0]),fd)+20*p)/(kc[0]+20);if(k!=5&&k!=6)f[n++]=log(p)-lb;
   if(k==5||k==6)continue;float p1=(gt(AT,mix(e[k],q.k[1]),fd)+15*p)/(kc[1]+15);p1=(gt(AT,mix(e[k],q.k[2]),fd)+10*p1)/(kc[2]+10);float p2=(gt(AT,mix(e[k],q.k[3]),fd)+10*p)/(kc[3]+10);f[n++]=log(p1)-lb;f[n++]=log(p2)-lb;sum+=max(p1,p2)>0?log(sqrt(p1*p2))-lb:0;}
 f[n++]=sum;float st=0;for(int t=i;t<=j;t++){const W&w=VW[c.t[t]];if(w.stop)continue;for(int k=1;k<4;k++)st=max(st,gt(AT,mix(mix(21,w.stem),q.k[k]),fd)/(kc[k]+10)*idf[w.stem]);}f[n++]=st;
 f[n++]=log(1+kc[1]);f[n++]=log(1+kc[3]);
 f[n++]=L;f[n++]=q.ty;f[n++]=z.ss[s]/z.tot;f[n++]=z.ss[s]/(z.mxs+1e-6);f[n++]=z.rk[s];f[n++]=z.sb[s]/z.tot;f[n++]=(s?z.ss[s-1]:0)/z.tot;f[n++]=(s+1<c.ns?z.ss[s+1]:0)/z.tot;
 float in=0,ni=0,idm=0,ids=0,capn=0,dg=0,pn=0,stn=0;for(int t=i;t<=j;t++){const W&w=VW[c.t[t]];in+=z.m[t];ni+=z.inq[t];idm=max(idm,idf[w.stem]);ids+=w.stop?0:idf[w.stem];capn+=w.cap;dg+=w.dig;pn+=w.punct;stn+=w.stop;}
 f[n++]=in/z.tot;f[n++]=ni/L;f[n++]=z.inq[i];f[n++]=z.inq[j];f[n++]=idm;f[n++]=ids/L;f[n++]=capn/L;f[n++]=dg/L;f[n++]=pn;f[n++]=stn/L;
 f[n++]=z.L[i]/z.tot;f[n++]=z.R[j]/z.tot;f[n++]=z.L2[i]/z.tot;f[n++]=z.R2[j]/z.tot;f[n++]=(z.L[i]+z.R[j])/z.tot;f[n++]=(z.L2[i]+z.R2[j])/z.tot;f[n++]=max(z.L[i],z.R[j])/z.tot;
 int dl=40,dr=40,ql=-1,qr=-1;for(int t=i-1;t>=0&&i-t<40;t--)if(z.inq[t]){dl=i-t;ql=z.qp[t];break;}for(int t=j+1;t<N&&t-j<40;t++)if(z.inq[t]){dr=t-j;qr=z.qp[t];break;}f[n++]=dl;f[n++]=dr;f[n++]=min(dl,dr);
 // alignment with the wh slot: is the closest question word (in question order) adjacent to the span?
 int wh=max(q.wh,0);f[n++]=ql<0?30:ql-wh;f[n++]=qr<0?30:qr-wh;{float x=0;for(int d=1;d<=4;d++){int ta=j+d,tb=i-d;int qa=wh+d,qb=wh-d;if(ta<N&&qa<(int)q.t.size()&&VW[c.t[ta]].stem==VW[q.t[qa]].stem)x+=1;if(tb>=0&&qb>=0&&VW[c.t[tb]].stem==VW[q.t[qb]].stem)x+=1;}f[n++]=x;}
 {int hd=0,dm=50;if(q.foc){for(int t=max(0,i-12);t<min(N,j+13);t++)if(VW[c.t[t]].stem==q.foc){int d=t<i?i-t:t>j?t-j:0;dm=min(dm,d);hd=1;}}f[n++]=dm;(void)hd;}
 f[n++]=i?VW[c.t[i-1]].cap&&a.cap:0;f[n++]=j+1<N?VW[c.t[j+1]].cap&&b.cap:0;f[n++]=i?(VW[c.t[i-1]].dig?2:VW[c.t[i-1]].punct?1:VW[c.t[i-1]].stop?3:0):4;f[n++]=j+1<N?(VW[c.t[j+1]].dig?2:VW[c.t[j+1]].punct?1:VW[c.t[j+1]].stop?3:0):4;
 {int qn=0,pa=0;for(int t=i;t<=j;t++){auto&w=NM[c.t[t]];qn+=w=="\"";pa+=w=="("?1:w==")"?-1:0;}f[n++]=qn%2;f[n++]=pa;}
 {float mx=0;for(int a=0;a<c.ns;a++)mx=max(mx,z.so[a]+z.ss[a]);f[n++]=z.so[s]/z.tot;f[n++]=(z.so[s]+z.ss[s])/(mx+1e-6);f[n++]=mx/z.tot;float l=0,r=0;for(int t=max(0,i-6);t<i;t++)if(c.sid[t]==s)l=max(l,z.am[t]);for(int t=j+1;t<min(N,j+7);t++)if(c.sid[t]==s)r=max(r,z.am[t]);f[n++]=l;f[n++]=r;}
 {int oc=0;for(int t=0;t+L<=N;t++){bool e=true;for(int k=0;k<L&&e;k++)e=VW[c.t[t+k]].low==VW[c.t[i+k]].low;oc+=e;}f[n++]=oc;int cl=0,cr=0;for(int t=i-1;t>=0&&c.sid[t]==s&&NM[c.t[t]]!=",";t--)cl++;for(int t=j+1;t<N&&c.sid[t]==s&&NM[c.t[t]]!=",";t++)cr++;f[n++]=min(cl,20);f[n++]=min(cr,20);
  // idf-weighted question coverage inside the comma-delimited clause around the span
  float cv=0;set<int>sn;for(int t=max(0,i-cl);t<min(N,j+1+cr);t++)if(z.inq[t]&&sn.insert(z.qp[t]).second)cv+=z.m[t];f[n++]=cv/z.tot;}
 f[n++]=(float)i/N;f[n++]=i==0||c.sid[i-1]!=s;f[n++]=z.nq;f[n++]=(float)q.t.size();f[n++]=z.mxs/z.tot;f[n++]=N;return n;}
// ---------- histogram random forest (bagged variance-reduction regression trees) ----------
struct RF{int F;vector<vector<float>>cut;struct N{int f,b,l,r;float v;};vector<vector<N>>T;
 void quant(const vector<float>&X,int F_){F=F_;size_t n=X.size()/F;cut.assign(F,{});
  #pragma omp parallel for
  for(int k=0;k<F;k++){vector<float>v;for(size_t i=0;i<n;i+=max<size_t>(1,n/100000))v.push_back(X[i*F+k]);sort(v.begin(),v.end());for(int b=1;b<64;b++){float c=v[v.size()*b/64];if(cut[k].empty()||c>cut[k].back())cut[k].push_back(c);}}}
 inline void bin(const float*x,unsigned char*o)const{for(int k=0;k<F;k++)o[k]=lower_bound(cut[k].begin(),cut[k].end(),x[k])-cut[k].begin();}
 void fit(const vector<unsigned char>&B,const vector<float>&y,int nt,int ml,int mt,size_t cap,int seed){size_t n=y.size();T.assign(nt,{});
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<nt;t++){mt19937 g(seed+t);vector<int>ix;double p=min(.63,(double)cap/n);for(size_t i=0;i<n;i++)if(g()<p*4294967296.)ix.push_back(i);auto&R=T[t];struct J{int id,a,b;};vector<J>st{{0,0,(int)ix.size()}};R.push_back({-1,0,0,0,0});vector<int>fs(F);iota(fs.begin(),fs.end(),0);
   while(st.size()){J j=st.back();st.pop_back();int m=j.b-j.a;double s=0;for(int i=j.a;i<j.b;i++)s+=y[ix[i]];R[j.id].v=s/m;R[j.id].f=-1;if(m<2*ml)continue;double best=s*s/m+1e-7*m;int bf=-1,bb=0;
    for(int q=0;q<mt;q++){int r=q+g()%(F-q);swap(fs[q],fs[r]);int k=fs[q];float hs[64]={0};int hc[64]={0};for(int i=j.a;i<j.b;i++){int b=B[(size_t)ix[i]*F+k];hs[b]+=y[ix[i]];hc[b]++;}double ls=0;int lc=0;for(int b=0;b<63;b++){ls+=hs[b];lc+=hc[b];if(lc<ml)continue;if(m-lc<ml)break;double v=ls*ls/lc+(s-ls)*(s-ls)/(m-lc);if(v>best)best=v,bf=k,bb=b;}}
    if(bf<0)continue;int mid=partition(ix.begin()+j.a,ix.begin()+j.b,[&](int i){return B[(size_t)i*F+bf]<=bb;})-ix.begin();int l=R.size();R.push_back({-1,0,0,0,0});R.push_back({-1,0,0,0,0});R[j.id].f=bf;R[j.id].b=bb;R[j.id].l=l;R[j.id].r=l+1;st.push_back({l,j.a,mid});st.push_back({l+1,mid,j.b});}}}
 inline float pred(const unsigned char*b)const{double s=0;for(auto&t:T){int i=0;while(t[i].f>=0)i=b[t[i].f]<=t[i].b?t[i].l:t[i].r;s+=t[i].v;}return s/T.size();}};
static float tf1(const Ctx&c,int i,int j,const vector<pair<int,int>>&g){float b=0;for(auto&x:g){int m=0,la=0,lb=0;static thread_local map<int,int>h;h.clear();auto ig=[&](int w){return VW[w].punct||NM[VW[w].low]=="the"||NM[VW[w].low]=="a"||NM[VW[w].low]=="an";};for(int t=x.first;t<=x.second;t++)if(!ig(c.t[t]))h[VW[c.t[t]].low]++,lb++;for(int t=i;t<=j;t++)if(!ig(c.t[t])){la++;auto it=h.find(VW[c.t[t]].low);if(it!=h.end()&&it->second-->0)m++;}if(m)b=max(b,2.f*m/(la+lb));}return b;}
int main(int argc,char**argv){string d=argv[1];for(int i=2;i+1<argc;i+=2)O[argv[i]]=atof(argv[i+1]);double T0=omp_get_wtime();auto lg=[&](const char*m){fprintf(stderr,"[%.0fs] %s\n",omp_get_wtime()-T0,m);};
 {istringstream s("a an the of in on at to for and or is was were are be been being did do does by with from as that which who whom whose what when where why how many much it its his her their they he she has have had this these those there s t not but than then into about also such can could would will may might some any i you we our your if so"); string w;while(s>>w)STOP.insert(w);}intern("<0>");ML=opt("ml",10);
 for(const char*w:{"of","and","or","s","t","is","was","were","are","be","been","had","has","that","which","but","than"})BF.insert(intern(w));for(const char*w:{"of","and","or","the","a","an","in","on","at","to","for","is","was","were","are","be","by","with","from","as","that","which","his","her","its","their","but","than"})BL.insert(intern(w));
 rd(d+"/tr",4,true);int ntr=Q.size();rd(d+"/te",4,false);idf.assign(NM.size(),0);{vector<int>df(NM.size(),0),la(NM.size(),-1);int nd=0;for(size_t c=0;c<CX.size();c++)if(CX[c].fold>=0){nd++;for(int t:CX[c].t){int s=VW[t].stem;if(la[s]!=(int)c)la[s]=c,df[s]++;}}for(size_t i=0;i<idf.size();i++)idf[i]=log((nd+1.)/(df[i]+.5));}
 build(ntr);lg("tables");float tmp[256];int F;{QC z;prep(Q[0],z);F=feat(Q[0],z,0,0,tmp);}
 int NG=opt("neg",20);double sub=opt("sub",1);vector<vector<float>>LX(omp_get_max_threads()),LY(omp_get_max_threads());
 auto sample=[&](const RF*rf){
  #pragma omp parallel for schedule(dynamic,100)
  for(int qi=0;qi<ntr;qi++){mt19937 g(qi*7+(rf?3:1));if(g()%1000>=sub*1000)continue;auto&q=Q[qi];auto&c=CX[q.c];QC z;prep(q,z);auto&X=LX[omp_get_thread_num()];auto&Y=LY[omp_get_thread_num()];float f[256];
   vector<pair<int,int>>cs;cands(c,[&](int i,int j){cs.push_back({i,j});});if(cs.empty())continue;auto put=[&](int i,int j){int n=feat(q,z,i,j,f);X.insert(X.end(),f,f+n);Y.push_back(tf1(c,i,j,q.g));};
   if(rf){vector<pair<float,int>>s;unsigned char b[256];for(size_t k=0;k<cs.size();k++){feat(q,z,cs[k].first,cs[k].second,f);rf->bin(f,b);s.push_back({-rf->pred(b),(int)k});}int m=min<int>(opt("hard",12),s.size());partial_sort(s.begin(),s.begin()+m,s.end());for(int k=0;k<m;k++)put(cs[s[k].second].first,cs[s[k].second].second);continue;}
   if(q.g.size()){auto x=q.g[0];if(x.second-x.first<ML)put(x.first,x.second);vector<int>nr;for(size_t k=0;k<cs.size();k++)if(cs[k].first<=x.second+1&&cs[k].second>=x.first-1)nr.push_back(k);for(int k=0;k<6&&nr.size();k++){auto&y=cs[nr[g()%nr.size()]];put(y.first,y.second);}}
   for(int k=0;k<NG;k++){auto&y=cs[g()%cs.size()];if(z.ss[c.sid[y.first]]<z.mxs*.3&&g()%2)continue;put(y.first,y.second);}}};
 auto train=[&](RF&rf,int nt){vector<float>X,Y;for(auto&v:LX)X.insert(X.end(),v.begin(),v.end());for(auto&v:LY)Y.insert(Y.end(),v.begin(),v.end());if(rf.cut.empty())rf.quant(X,F);vector<unsigned char>B(X.size());
  #pragma omp parallel for
  for(size_t i=0;i<Y.size();i++)rf.bin(&X[i*F],&B[i*F]);fprintf(stderr,"rows %zu F %d\n",Y.size(),F);rf.fit(B,Y,nt,opt("leaf",10),opt("mt",F/3),opt("cap",600000),17);};
 RF rf;sample(0);train(rf,opt("hard",0)>0?24:opt("nt",100));lg("forest 1");if(opt("hard",0)>0){double s0=sub;sub=min(sub,opt("hsub",1));RF r0=rf;sample(&r0);sub=s0;lg("hard negatives");train(rf,opt("nt",100));lg("forest 2");}
 int K=opt("topk",5);vector<string>out(Q.size());
 #pragma omp parallel for schedule(dynamic,20)
 for(int qi=ntr;qi<(int)Q.size();qi++){auto&q=Q[qi];QC z;prep(q,z);float f[256];unsigned char b[256];vector<tuple<float,int,int>>s;cands(CX[q.c],[&](int i,int j){feat(q,z,i,j,f);rf.bin(f,b);s.push_back({-rf.pred(b),i,j});});int m=min<int>(K,s.size());partial_sort(s.begin(),s.begin()+m,s.end());ostringstream o;o<<q.id;for(int k=0;k<m;k++)o<<" "<<-get<0>(s[k])<<" "<<get<1>(s[k])<<" "<<get<2>(s[k]);if(s.size()){int n=feat(q,z,get<1>(s[0]),get<2>(s[0]),f);o<<" |";for(int k=0;k<n;k++)o<<" "<<f[k];}out[qi]=o.str();}
 ofstream o(d+"/o");for(int i=ntr;i<(int)Q.size();i++)o<<out[i]<<"\n";lg("done");}
'''
CFG = {'squad_v1': dict(nt=200, sub=.7, hsub=.7, hard=12, neg=12, cap=1000000), 'squad_v2': dict(nt=140, sub=.5, hsub=.5, hard=10, neg=10, cap=900000), 'adversarial_qa': dict(nt=250, hard=12, neg=12)}
TEMP = {'squad_v1': 50., 'squad_v2': 50., 'adversarial_qa': 25.}   # MBR sharpness, chosen on an internal split of train (--dev)
def run(tr, te, **o):
    D = tempfile.mkdtemp(); open(D + '/m.cpp', 'w').write(CPP); subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-w', '-o', D + '/m', D + '/m.cpp']); o = {'topk': 20, **o}
    with Pool(8) as p: I2.dump(D + '/tr', tr, p, True); TS = I2.dump(D + '/te', te, p, False)
    subprocess.check_call([D + '/m', D] + [str(x) for kv in o.items() for x in kv]); P, X = [[] for _ in te], [None] * len(te)
    for l in open(D + '/o'):
        l, _, f = l.partition('|'); l = l.split(); i = int(l[0]); T, c = TS[i], te[i]['context']; P[i] = [(float(l[k]), c[T[int(l[k + 1])][0]:T[int(l[k + 2])][1]]) for k in range(1, len(l), 3)]; X[i] = [float(x) for x in f.split()]
    shutil.rmtree(D); return P, X
def f1(a, b): c = sum((a & b).values()); return 2 * c / (sum(a.values()) + sum(b.values())) if c else 0.
def mbr(a):
    P, t = a
    if not P or t == 0: return P[0] if P else (0., '')
    N = [collections.Counter(I2.norm(x).split()) for _, x in P]; w = [math.exp(t * (s - P[0][0])) for s, _ in P]
    v = [sum(q * f1(n, m) for q, m in zip(w, N)) / sum(w) + 1e-6 * s for n, (s, _) in zip(N, P)]; k = max(range(len(P)), key=v.__getitem__); return v[k], P[k][1]
def abst(P, B, X):       # features for the answer / abstain regression
    n = max(len(x) for x in X if x); return np.array([[b[0], *([s for s, _ in p[:5]] + [0] * 5)[:5], sum(s for s, _ in p), *(x or [0] * n)] for p, b, x in zip(P, B, X)])
def ev(ans, R): s = [I2.score(a, r['answers']['text']) for a, r in zip(ans, R)]; return {'f1': 100 * sum(x[0] for x in s) / len(s), 'em': 100 * sum(x[1] for x in s) / len(s)}
def gain(B, R): return np.array([I2.score(b[1], r['answers']['text'])[0] - (not r['answers']['text']) for b, r in zip(B, R)])

def main(ds, dev):
    t0 = time.time(); tr = load(CAT, ds, 'train'); o = CFG[ds]; ET = lambda: ExtraTreesRegressor(400, min_samples_leaf=15, max_features=.3, n_jobs=8, random_state=0)
    with Pool(8) as pool:
        B = lambda P, t=TEMP[ds]: pool.map(mbr, [(p, t) for p in P], chunksize=200)
        if dev:
            a, b = I2.split(tr, 12); b = random.Random(0).sample(b, min(3000, len(b)))
            if ds != 'adversarial_qa': o = {**o, 'sub': .2, 'hsub': .2, 'nt': 80}
            P, X = run(a, b, **o); r = {t: round(ev([x[1] for x in B(P, t)], b)['f1'], 2) for t in (0, 6, 12, 25, 50)}; print('DEV', ds, 'MBR temp', r, 'second half', round(ev([x[1] for x in B(P, 0)][len(b) // 2:], b[len(b) // 2:])['f1'], 2), round(time.time() - t0), flush=True)
            if ds == 'squad_v2': b1 = B(P); h = len(b) // 2; A = abst(P, b1, X); q = ET().fit(A[:h], gain(b1[:h], b[:h])).predict(A[h:]); print('DEV v2 abstain', ev([x[1] if v > 0 else '' for x, v in zip(b1[h:], q)], b[h:]), 'answered', np.mean(q > 0), flush=True)
            return
        if ds == 'squad_v2': a, b = I2.split(tr, 7); P, X = run(a, b, **o); b1 = B(P); m = ET().fit(abst(P, b1, X), gain(b1, b))
        te = load(CAT, ds, 'validation'); P, X = run(tr, te, **o); b1 = B(P); ans = [x[1] for x in b1]
        if ds == 'squad_v2': ans = [x if v > 0 else '' for x, v in zip(ans, m.predict(abst(P, b1, X)))]
    save(3, CAT, ds, 'Span forest with hard-negative second round, word-association features, MBR span choice' + (', regression abstention' if ds == 'squad_v2' else ''), 'validation', len(tr), len(te), ev(ans, te), t0)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--dev']
    for d in a or ['squad_v1', 'squad_v2', 'adversarial_qa']: main(d, '--dev' in sys.argv)
