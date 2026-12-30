#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

using Tokens = vector<int>;
using Parallel = pair<Tokens,Tokens>;
struct Lex {float p=1.f, count=0.f;};
struct Hash {
    size_t operator()(Tokens const& x) const noexcept {
        uint64_t h=1469598103934665603ull;
        for(int v:x) h=(h ^ (v+1))*1099511628211ull;
        return h;
    }
};
using Alternatives=unordered_map<Tokens,unsigned,Hash>;
struct Option { Tokens target; double score; };
using Table=unordered_map<Tokens,vector<Option>,Hash>;
static Tokens parse(string s){istringstream is(s); Tokens out; int token; while(is>>token) out.push_back(token); return out;}
static uint64_t key(int a,int b){return (uint64_t(uint32_t(a))<<32)|uint32_t(b);}
struct Model{
    vector<unordered_map<int,Lex>> lex;
    unordered_map<uint64_t,int> lm;
    unordered_map<int,int> uni;
    Table table;
    double distance(int i,int j,int n,int m) const {
        return abs((i+.5)-(j+.5)*n/m);
    }
    pair<int,int> window(int j,int n,int m) const {
        int center=int((j+.5)*n/m);
        return {max(0,center-10),min(n,center+11)};
    }
    void train(const vector<Parallel>& rows,int vocab){
        lex.resize(vocab);
        vector<double> decay(6000);
        for(int i=0;i<(int)decay.size();i++) decay[i]=exp(-.12*i/100.);
        auto prior=[&](int i,int j,int n,int m){return decay[min(5999,int(100*distance(i,j,n,m)))];};
        for(auto& [s,t]:rows){
            int prev=0;
            for(int j=0;j<(int)t.size();j++){
                auto [lo,hi]=window(j,s.size(),t.size());
                for(int i=lo;i<hi;i++) lex[s[i]].try_emplace(t[j]);
                lm[key(prev,t[j])]++; uni[prev]++; prev=t[j];
            }
            lm[key(prev,0)]++; uni[prev]++;
        }
        for(auto& row:lex) for(auto& [t,v]:row) v.p=1.f/max(1.,double(row.size()));
        for(int pass=0;pass<4;pass++){
            for(auto& [s,t]:rows){
                for(int j=0;j<(int)t.size();j++){
                    auto [lo,hi]=window(j,s.size(),t.size());
                    double den=1e-10,ps[24]; Lex* values[24];
                    for(int i=lo;i<hi;i++){
                        Lex* v=&lex[s[i]].at(t[j]); values[i-lo]=v;
                        ps[i-lo]=v->p*prior(i,j,s.size(),t.size()); den+=ps[i-lo];
                    }
                    for(int i=lo;i<hi;i++) values[i-lo]->count+=ps[i-lo]/den;
                }
            }
            for(auto& row:lex){
                double sum=0; for(auto& [t,v]:row) sum+=v.count+1e-8;
                for(auto& [t,v]:row){v.p=(v.count+1e-8)/sum;v.count=0;}
            }
        }
        unordered_map<Tokens,Alternatives,Hash> counts;
        for(auto& [s,t]:rows){
            int n=s.size(),m=t.size(); if(!n||!m) continue;
            vector<int> al(m),left(n,m),right(n,-1);
            for(int j=0;j<m;j++){
                auto [lo,hi]=window(j,n,m); int best=lo; double score=-1;
                for(int i=lo;i<hi;i++){
                    double p=lex[s[i]].at(t[j]).p*prior(i,j,n,m);
                    if(p>score){score=p;best=i;}
                }
                al[j]=best; left[best]=min(left[best],j); right[best]=max(right[best],j);
            }
            for(int i=0;i<n;i++){
                int l=m,r=-1;
                for(int k=i;k<min(n,i+5);k++){
                    l=min(l,left[k]);r=max(r,right[k]);
                    if(r<l||r-l>9) continue;
                    bool valid=true;
                    for(int j=l;j<=r;j++) if(al[j]<i||al[j]>k){valid=false;break;}
                    if(valid) counts[Tokens(s.begin()+i,s.begin()+k+1)][Tokens(t.begin()+l,t.begin()+r+1)]++;
                }
            }
        }
        while(!counts.empty()){
            auto entry=counts.extract(counts.begin()); auto& variants=entry.mapped();
            unsigned total=0;for(auto& [t,c]:variants) total+=c;
            if(entry.key().size()>1&&total<2) continue;
            vector<Option> options;
            for(auto& [t,c]:variants) options.push_back({t,log((double)c/(total+1.))+0.25*log1p(c)});
            sort(options.begin(),options.end(),[](auto&a,auto&b){if(a.score!=b.score)return a.score>b.score;return a.target<b.target;});
            if(options.size()>4) options.resize(4);
            table.emplace(move(entry.key()),move(options));
        }
    }
    double bigram(int prev,int next) const{
        auto p=lm.find(key(prev,next)); auto u=uni.find(prev);
        return log(((p==lm.end()?0:p->second)+.2)/((u==uni.end()?0:u->second)+32.));
    }
    Tokens decode(const Tokens& s,double lmweight) const{
        struct State{double v;Tokens out;int prev;};
        const int n=s.size();
        vector<vector<State>> chart(n+1);chart[0].push_back({0,{},0});
        for(int i=0;i<n;i++){
            auto& states=chart[i];
            sort(states.begin(),states.end(),[](auto&a,auto&b){return a.v>b.v;});
            if(states.size()>5)states.resize(5);
            for(int k=i;k<min(i+5,n);k++){
                Tokens src(s.begin()+i,s.begin()+k+1);
                auto found=table.find(src);vector<Option> fallback;
                if(found==table.end()){
                    if(k!=i)continue;
                    int best=-s[i];double prob=0;
                    if(s[i]>=0 && s[i]<(int)lex.size())
                        for(auto& [t,v]:lex[s[i]])if(v.p>prob){prob=v.p;best=t;}
                    fallback.push_back({{best},-3.});
                }
                const auto& opts=found==table.end()?fallback:found->second;
                for(const auto& state:states) for(auto& opt:opts){
                    int prev=state.prev;
                    double val=state.v+opt.score-1.4;
                    for(int t:opt.target){if(lmweight)val+=lmweight*(bigram(prev,t)+3.);prev=t;}
                    auto& dest=chart[k+1]; auto it=find_if(dest.begin(),dest.end(),[&](auto& st){return st.prev==prev;});
                    if(it!=dest.end() && it->v>=val)continue;
                    State next={val,state.out,prev};next.out.insert(next.out.end(),opt.target.begin(),opt.target.end());
                    if(it==dest.end())dest.push_back(move(next));else *it=move(next);
                }
            }
        }
        auto& last=chart[n];return max_element(last.begin(),last.end(),[](auto&a,auto&b){return a.v<b.v;})->out;
    }
};
int main(int argc,char** argv){
    ifstream train(argv[1]); string line;
    vector<Parallel> rows;int vocab=1;
    while(getline(train,line)){auto sep=line.find('\t');auto s=parse(line.substr(0,sep));auto t=parse(line.substr(sep+1));
        for(int x:s)vocab=max(vocab,x+1);
        if(!s.empty()&&!t.empty())rows.emplace_back(move(s),move(t));
    }
    Model model;model.train(rows,vocab);rows.clear();rows.shrink_to_fit();
    cout<<"READY"<<endl;
    while(getline(cin,line)){
        const auto sep=line.find('\t');double lm=stod(line.substr(0,sep)); auto seq=parse(line.substr(sep+1));
        auto out=model.decode(seq,lm);for(int x:out)cout<<x<<' ';cout<<endl;
    }
}
