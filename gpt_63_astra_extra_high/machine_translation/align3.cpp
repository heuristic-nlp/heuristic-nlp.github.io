#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <vector>
using namespace std;
using U=uint64_t;
using V=vector<int>;
U pairkey(int a,int b){return (U(uint32_t(a))<<32)|uint32_t(b);}
U push(U h,int v){return (h^U(v+411))*1099511628211ULL;}
constexpr int L=6, R=9, B=9;
struct Sentence {V e,f,ids;};
vector<Sentence> corpus;
vector<int> uni;
unordered_map<U,int> bi,tri;
double tokens=0;
template<class T> int get(const T& m,U k){auto it=m.find(k);return it==m.end()?0:it->second;}
double lm(int a,int b,int c){
    double p=(uni[c]+0.1)/(tokens+.1*uni.size());
    double pb=(get(bi,pairkey(b,c))+6*p)/(uni[b]+6.);
    U prefix=pairkey(a,b);
    return log((get(tri,push(prefix,c))+4*pb)/(get(bi,prefix)+4.));
}
void trainlm(const V& f){
    int a=1,b=1;uni[1]++;++bi[pairkey(a,b)];
    for(int c:f){
        ++tri[push(pairkey(a,b),c)];++uni[c];++bi[pairkey(b,c)];a=b;b=c;tokens++;
    }
    ++tri[push(pairkey(a,b),2)];++uni[2];++bi[pairkey(b,2)];tokens++;
}
vector<float> fw,bw;
float diag[68][68][68];
float posweight(int i,int j,int n,int m){
    return diag[n][i][min(n-1,int((j+.5)*n/m))];
}
void alignmodel(int ne,int nf){
    for(int n=1;n<=66;n++)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
        diag[n][i][j]=exp(-5.5*abs(i-j)/(n+1.));
    unordered_map<U,int> dict;
    dict.reserve(5000000);
    V src,trg;
    for(auto& s:corpus){
        s.ids.reserve(s.e.size()*s.f.size());
        for(int f:s.f)for(int e:s.e){
            auto info=dict.emplace(pairkey(e,f),src.size());
            if(info.second){src.push_back(e);trg.push_back(f);}
            s.ids.push_back(info.first->second);
        }
    }
    dict.clear();dict.rehash(0);
    fw.assign(src.size(),1.f);
    bw.assign(src.size(),1.f);
    vector<float> cnt(src.size()),tot(ne);
    for(int step=0;step<5;++step){
        fill(cnt.begin(),cnt.end(),0.f);
        fill(tot.begin(),tot.end(),0.f);
        for(auto& s:corpus){
            int n=s.e.size(),m=s.f.size();
            float buf[68];
            for(int j=0;j<m;++j){
                float z=1e-15f;
                for(int i=0;i<n;++i){
                    buf[i]=fw[s.ids[j*n+i]]*posweight(i,j,n,m);
                    z+=buf[i];
                }
                for(int i=0;i<n;++i)cnt[s.ids[j*n+i]]+=buf[i]/z;
            }
        }
        for(size_t k=0;k<cnt.size();++k)tot[src[k]]+=cnt[k];
        for(size_t k=0;k<cnt.size();++k)fw[k]=(cnt[k]+1e-10f)/(tot[src[k]]+.001f);
    }
    tot.resize(nf);
    for(int step=0;step<5;++step){
        fill(cnt.begin(),cnt.end(),0.f);
        fill(tot.begin(),tot.end(),0.f);
        for(auto& s:corpus){
            int n=s.e.size(),m=s.f.size();
            float buf[68];
            for(int i=0;i<n;++i){
                float z=1e-15f;
                for(int j=0;j<m;++j){
                    buf[j]=bw[s.ids[j*n+i]]*posweight(j,i,m,n);
                    z+=buf[j];
                }
                for(int j=0;j<m;++j)cnt[s.ids[j*n+i]]+=buf[j]/z;
            }
        }
        for(size_t k=0;k<cnt.size();++k)tot[trg[k]]+=cnt[k];
        for(size_t k=0;k<cnt.size();++k)bw[k]=(cnt[k]+1.e-10f)/(tot[trg[k]]+.001f);
    }
}
struct Event {U key,answer;int sid;uint8_t j,len,width;float lex;};
struct Option {V out;float score;};
unordered_map<U,vector<Option>> table;
void extract(vector<Event>& events,int id){
    auto& s=corpus[id];int n=s.e.size(),m=s.f.size();
    V a(m,-1);vector<float> conf(m);
    for(int j=0;j<m;++j){
        float best=-1;
        for(int i=0;i<n;++i){
            int ix=s.ids[j*n+i];
            float f=pow(fw[ix]+1.e-9f,.68f)*pow(bw[ix]+1.e-9f,.32f);
            float v=f*posweight(i,j,n,m);
            if(v>best){best=v;a[j]=i;conf[j]=f;}
        }
    }
    V rev(n,-1);
    for(int i=0;i<n;i++){
        float best=-1.;
        for(int j=0;j<m;++j){
            float q=bw[s.ids[j*n+i]]*posweight(j,i,m,n);
            if(q>best){best=q;rev[i]=j;}
        }
    }
    for(int i=0;i<n;i++){
        int lo=m,hi=-1;U key=0;
        for(int k=i;k<min(n,i+L);++k){
            key=push(key,s.e[k]);
            bool add=false;
            for(int j=0;j<m;++j)if(a[j]==k){lo=min(j,lo);hi=max(j,hi);add=true;}
            if(hi<0||hi-lo+1>R)continue;
            if(!add && (rev[k]<lo || rev[k]>hi))continue;
            if((rev[i]<lo||rev[i]>hi)&&find(a.begin(),a.end(),i)==a.end())continue;
            U ans=0;bool ok=true;float q=0;
            for(int j=lo;j<=hi;j++){
                if(a[j]<i||a[j]>k){ok=false;break;}
                q+=log(conf[j]+.00001f);
                ans=push(ans,s.f[j]);
            }
            if(ok)events.push_back({key,ans,id,(uint8_t)lo,(uint8_t)(hi-lo+1),(uint8_t)(k-i+1),q});
        }
    }
}
void phrases(){
    vector<Event> events;
    events.reserve(size_t(tokens)*3);
    for(int i=0;i<int(corpus.size());++i){
        extract(events,i);
        V().swap(corpus[i].ids);
    }
    vector<float>().swap(fw);vector<float>().swap(bw);
    sort(events.begin(),events.end(),[](auto& a,auto& b){return a.key==b.key?a.answer<b.answer:a.key<b.key;});
    for(size_t b=0,e;b<events.size();b=e){
        e=b+1;
        while(e<events.size()&&events[e].key==events[b].key)++e;
        if(e-b==1 && events[b].width>1 && (events[b].width>3 || events[b].lex < -1.15*events[b].len))continue;
        vector<Option> opts;
        for(size_t u=b,v;u<e;u=v){
            v=u+1;
            while(v<e&&events[v].answer==events[u].answer)++v;
            auto& ev=events[u];
            if((v-u)*200<e-b)continue;
            auto& trg=corpus[ev.sid].f;
            float score=log((v-u+.05)/(e-b+.5))+.32*ev.lex-.38*(e-b==1)-.18*abs(int(ev.width)-int(ev.len));
            opts.push_back({V(trg.begin()+ev.j,trg.begin()+ev.j+ev.len),score});
        }
        if(opts.empty())continue;
        stable_sort(opts.begin(),opts.end(),[](auto&a,auto&b){return a.score>b.score;});
        if(opts.size()>12)opts.resize(12);
        table.emplace(events[b].key,move(opts));
    }
    vector<Sentence>().swap(corpus);
}
struct State {double v;int a,b;V seq;};
void prune(vector<State>& stack){
    stable_sort(stack.begin(),stack.end(),[](const auto&u,const auto&v){return u.v>v.v;});
    int used=0;
    for(int r=0;r<(int)stack.size()&&used<B;r++){
        bool same=false;
        for(int j=0;j<used;j++)if(stack[j].b==stack[r].b && stack[j].a==stack[r].a){same=true;break;}
        if(same)continue;
        if(used!=r)stack[used]=move(stack[r]);
        ++used;
    }
    stack.resize(used);
}
V decode(const V& x,double weight,double bonus){
    int n=x.size();
    vector<vector<State>> dp(n+1);
    dp[0].push_back({0.,1,1,{}});
    for(int i=0;i<n;++i){
        prune(dp[i]);
        U h=0;
        for(int k=i;k<min(n,i+L);++k){
            if(x[k]==0&&k>i)break;
            h=push(h,x[k]);
            auto hit=table.find(h);
            if(k>i&&hit==table.end())continue;
            vector<Option> copy;
            if(hit==table.end())copy.push_back({{-i-1},-2.0f});
            auto& opts=hit==table.end()?copy:hit->second;
            for(const auto& s:dp[i])for(const auto& opt:opts){
                State t=s;
                t.v+=opt.score-.55;
                for(int c:opt.out){
                    t.v+=bonus+weight*(c<0?-9.:lm(t.a,t.b,c));
                    t.a=t.b;t.b=max(0,c);t.seq.push_back(c);
                }
                dp[k+1].push_back(move(t));
            }
            if(x[k]==0)break;
        }
        vector<State>().swap(dp[i]);
    }
    for(auto& s:dp[n])s.v+=weight*lm(s.a,s.b,2);
    prune(dp[n]);
    return dp[n].front().seq;
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    ifstream in(argv[1]);
    int ne,nf;in>>ne>>nf;
    uni.resize(nf);
    int n,m;
    while(in>>n>>m){
        Sentence s;
        s.e.resize(n);s.f.resize(m);
        for(int& i:s.e)in>>i;
        for(int& i:s.f)in>>i;
        trainlm(s.f);corpus.emplace_back(move(s));
    }
    alignmodel(ne,nf);phrases();
    cout<<"ready"<<endl;
    double w,b;
    while(cin>>n>>w>>b){
        V x(n);for(auto& i:x)cin>>i;
        V y=decode(x,w,b);
        for(int i:y)cout<<i<<' ';
        cout<<endl;
    }
}
