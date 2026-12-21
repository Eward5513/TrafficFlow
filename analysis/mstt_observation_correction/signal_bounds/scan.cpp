// SUMO 1.19 FCD (one element per line). All coordinates are integer centimetres.
// One day, all draws. No ID is converted to a number or emitted to the archive.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <zlib.h>
using namespace std;
using Mask = unsigned;
constexpr int N=1406, S=288, DAY=86400, MAXG=20;
static_assert(sizeof(int)==4);
void check(bool ok, string_view what) {
    if(!ok) throw runtime_error(string(what));
}
template<class Fn> void each(Mask mask,Fn f) {
    for(;mask;mask&=mask-1) f(__builtin_ctz(mask));
}
template<class T> void dump(const string& path,const vector<T>& v) {
    ofstream f(path,ios::binary);
    f.write((const char*)v.data(),v.size()*sizeof(T));
    f.close();
    check(bool(f),path);
}
string_view field(const char* s,const char* k) {
    auto a=strstr(s,k);
    check(a!=nullptr,k);
    a+=strlen(k);
    auto b=strchr(a,'"');
    check(b && b>a,k);
    return {a,size_t(b-a)};
}
int hundred(string_view s) {
    int n=0,scale=-1,sign=1;
    if(s[0]=='-'){sign=-1;s.remove_prefix(1);}
    for(char c:s){
        if(c=='.' && scale<0){scale=0;continue;}
        check(c>='0' && c<='9' && scale<2,"decimal precision");
        n=n*10+c-'0';
        if(scale>=0) ++scale;
    }
    return sign*n*(scale<=0?100:scale==1?10:1);
}
template<class Fn> long long stream(const char* name,Fn fn) {
    gzFile f=gzopen(name,"rb");
    check(f!=nullptr,name);
    gzbuffer(f,4<<20);
    char line[32768];
    long long bytes=0;
    while(gzgets(f,line,sizeof(line))) {
        size_t n=strlen(line);
        check(n<sizeof(line)-1,"XML line too long");
        bytes+=n;
        fn(line+strspn(line," \t"),bytes);
    }
    check(gzeof(f) && gzclose(f)==Z_OK,name);
    return bytes;
}
struct Lane {
    int edge,j,length,unique;
    string base,peak;
    char color(int t) const {
        auto& program=t>=54900 && t<75000?peak:base;
        return program[t%program.size()];
    }
};
struct Part {int slot,j,a,b,cycle,len,left,right;};
struct State {int in=0,out=0,end=0,count=0,sum=0;};
struct Cell {
    int x=0, seen=0, parked=0, starts=0, s=0, same=0, seenCycle=0, parkedCycle=0;
    int through=0, clear=0, old=0, censored=0, changed=0, repeat=0, slow=0, other=0;
    int far=0, front=0, gap=0, farOK=0, subtract=0, pairOK=0, why=0;
    int farTime=0,farLane=0,farCar=0,pairTime=0,pairLane=0,pairA=0,pairB=0;
    int red=0,green=0,postGreen=0,unique=0,records=0,release=0,exited=0;
    int carry=0,tailTime=0,tailLane=0,tailCar=0,noPair=0,parkedOld=0;
    // Only the scoring functions write the following fields.
    int first=0,last=0,hidden=0,strictHidden=0;
};
struct Car {
    const string* id=nullptr;
    Mask mask=0;
    int lane=-1,eid=0,enter=-1,frag=-1,last=-1,dist=0,type=0,still=0,stop=-1;
    int lastSeen=-1,lastPark=-1,lastCycle=-1,lastParkCycle=-1;
    int lastStop=-1;
    Mask counted=0,strict=0;
    bool enteredStop=false,everStill=false,changed=false,park=false,arrived=false,continuous=false;
};
struct LaneSlice {
    vector<Car*> cars;
    array<int,MAXG> clearAt{};
};
vector<Lane> lanes;
vector<LaneSlice> slices;
vector<Part> parts;
vector<vector<int>> at;
vector<vector<State>> states;
vector<vector<Cell>> obs;
vector<array<int,4>> entries; // time, lane, draw mask, type
vector<array<int,9>> stops;   // event key, lane, evidence time, front dist, run length at detection, last, repeat, changed, old
vector<array<int,6>> witnesses;
vector<array<int,2>> truth; // per-fragment total, current-second arrivals
vector<array<int,4>> hist;
vector<int> stamp, tickN;
int G=0,t=-1;
bool train=false;
long long events=0,records=0,observations=0,duplicates=0,gaps=0,unknown=0,reentry=0;
unordered_map<string,Car> cars;
unordered_map<string,int> indexOf;
vector<int> touched,entered;
int current(int j){return at[j][t];}
template<class Fn> void state(Mask mask,int time,int edge,Fn fn){
    int k=time/300*N+edge;
    fn(states[G][k]);
    each(mask,[&](int g){fn(states[g][k]);});
}
void leave(Car& v,int next) {
    int l=v.lane;
    const auto& lane=lanes[l];
    state(v.mask,t,lane.edge,[](State& z){++z.out;});
    if(lane.j<0) return;
    // Disappearance alone does not imply a crossing. Require a subsequent observed lane.
    bool passed=next>=0 && v.last==t-1 && v.dist<=3000;
    each(v.mask,[&](int g){
        auto& z=obs[g][current(lane.j)];
        ++z.exited;
        if(!passed) return;
        if(!v.everStill && v.continuous) ++z.through;
        if(lane.color(t)=='g'){
            ++z.release;
            if(v.enteredStop) ++z.clear;
            slices[l].clearAt[g]=t;
        }
    });
}
void see(Car& v,int l,int pos,int speed,int type) {
    const auto& lane=lanes[l];
    int j=lane.j, f=current(j), c=parts[f].cycle;
    v.dist=lane.length-pos;
    v.type=type;
    bool was=v.park;
    v.park=v.still>=3 && lane.color(t)=='r' && v.dist>=0 && v.dist<=20000;
    bool start=v.park && !was;
    bool again=start && v.enteredStop && v.lastStop!=t-v.still+1;
    bool old=v.enter/300!=t/300;
    bool first=v.park && !v.enteredStop;
    if(start && v.mask){
        v.stop=int(stops.size());
        stops.push_back({v.eid,l,t,v.dist,v.still,t,again,v.changed,old});
    }
    if(v.park && v.mask) stops[v.stop][5]=t;
    each(v.mask,[&](int g){
        auto& z=obs[g][f];
        ++z.records;
        z.unique+=lane.unique;
        z.seen+=v.lastSeen!=f;
        z.seenCycle+=v.lastCycle!=c;
        z.old+=old && v.lastSeen!=f;
        z.carry+=parts[v.frag].cycle!=c && v.lastSeen!=f;
        z.censored+=t%300==299;
        z.changed+=v.lane!=l && v.enter<t;
        z.slow+=speed>30 && speed<200;
        z.other+=v.still>=3 && !v.park;
        z.red+=lane.color(t)=='r';
        z.green+=lane.color(t)=='g';
        z.postGreen+=v.enteredStop && lane.color(t)=='g' && v.still>=3;
        if(v.park){
            z.parked+=v.lastPark!=f;
            z.parkedOld+=old && v.lastPark!=f;
            z.parkedCycle+=v.lastParkCycle!=c;
            z.starts+=start;
            z.repeat+=again;
            if(first && !old){
                ++obs[g][v.frag].s;
                if(f==v.frag) ++z.same;
            }
        }
    });
    v.lastSeen=f;
    v.lastCycle=c;
    if(v.park){
        v.enteredStop=true;
        v.lastStop=t-v.still+1;
        v.lastPark=f;
        v.lastParkCycle=c;
    }
    auto& list=slices[l].cars;
    if(list.empty()) touched.push_back(l);
    list.push_back(&v);
}
// Visible-only geometry. The vector contains only this draw, including moving obstructions.
// Select a single interval at a common second. Convert to cars only after train calibration.
Car* visible(const vector<Car*>& list,int l,int f,int g) {
    auto& z=obs[g][f];
    Car *front=nullptr,*tail=nullptr,*prev=nullptr;
    int visibleAhead=0;
    bool blocked=false,old=false;
    for(auto a:list){
        bool newCar=a->enter/300==t/300;
        old|=!newCar;
        blocked|=!a->park || a->changed || !a->continuous;
        if(a->park) {
            if(!front) front=a;
            tail=a;
            int d=a->dist;
            if(prev && a->dist>prev->dist){
                int gap=d-prev->dist;
                z.gap=max(z.gap,gap);
                bool ordered=prev->enter<a->enter && prev->enter/300==t/300 && newCar;
                if(!ordered || prev->changed || a->changed || !prev->continuous || !a->continuous || gap>9000){
                    z.why|=8;
                }else if(gap>z.pairOK){
                    z.pairOK=gap;
                    z.pairTime=t;z.pairLane=l;z.pairA=prev->eid;z.pairB=a->eid;
                }
            }
            int cleared=slices[l].clearAt[g];
            bool clear=cleared>0 && cleared/300==t/300 && cleared<a->enter;
            if(old) z.why|=1;
            if(blocked) z.why|=2;
            if(!clear && t>=300) z.why|=4;
            if(!blocked && !old && (clear || t<300) && d>z.farOK){
                z.farOK=d;z.subtract=visibleAhead;
                z.farTime=t;z.farLane=l;z.farCar=a->eid;
            }
            prev=a;
        }else prev=nullptr;
        ++visibleAhead;
    }
    if(tail && (tail->dist>z.far || !z.far)){
        z.far=tail->dist;z.front=front->dist;
        z.tailTime=t;z.tailLane=l;z.tailCar=tail->eid;
    }
    if(tail && tail==front) ++z.noPair;
    return tail;
}
// The anchor was selected above without full queue membership. Only this function looks
// at unsampled cars. A physical entry carries its own union bits across lanes and cycles.
void scoreQueue(const vector<Car*>& all,Car* anchor,int f,int g,int l){
    if(!anchor) return;
    Mask bit=1u<<g;
    auto& z=obs[g][f];
    auto it=find(all.begin(),all.end(),anchor);
    int last=anchor->dist;
    while(it!=all.begin()){
        auto a=*--it;
        if(!a->park || last-a->dist>1400 || last<=a->dist) break;
        last=a->dist;
        if((a->mask&bit) || a->enter/300!=t/300) continue;
        bool fresh=!(a->counted&bit);
        bool strict=a->frag==f && anchor->frag==f && !(a->strict&bit);
        if(fresh || strict){
            z.hidden+=fresh;z.strictHidden+=strict;
            witnesses.push_back({t,l,anchor->eid,a->eid,g,int(fresh)+2*int(strict)});
            a->counted|=bit;
            if(strict) a->strict|=bit;
        }
    }
}
void finishSecond(){
    for(int l:touched){
        int f=current(lanes[l].j);
        auto& all=slices[l].cars;
        Mask eligible=0;
        for(auto a:all) if(a->park) eligible|=a->mask;
        if(eligible || train){
            sort(all.begin(),all.end(),[](auto a,auto b){
                return a->dist!=b->dist ? a->dist<b->dist : *a->id<*b->id;
            });
            if(train){
                Car* prev=nullptr;
                for(auto a:all){
                    if(a->park){
                        int d=a->dist-(prev?prev->dist:0);
                        if(!prev && d<=1000) hist.push_back({l,4+a->type,d,t});
                        if(prev && prev->park && d>=500 && d<=1400) hist.push_back({l,prev->type*2+a->type,d,t});
                    }
                    prev=a;
                }
            }
            vector<Car*> subset;
            each(eligible,[&](int g){
                subset.clear();
                for(auto a:all) if(a->mask&(1u<<g)) subset.push_back(a);
                auto anchor=visible(subset,l,f,g);
                scoreQueue(all,anchor,f,g,l);
            });
        }
        all.clear();
    }
    touched.clear();
    for(int f:entered){
        for(int g=0;g<G;++g){
            auto& z=obs[g][f];
            int& hits=tickN[f*G+g];
            if(hits){
                z.first=truth[f][0]-truth[f][1]+hits;
                z.last=truth[f][0];
                hits=0;
            }
        }
    }
    entered.clear();
}
void visit(const char* line){
    auto id=field(line," id=\"");
    auto key=field(line," lane=\"");
    auto it=indexOf.find(string(key));
    int l=it==indexOf.end()?-1:it->second;
    int edge=l<0?-1:lanes[l].edge;
    auto row=cars.try_emplace(string(id)).first;
    auto& v=row->second;
    v.id=&row->first;
    ++records;
    if(v.last==t) {++duplicates;throw runtime_error("duplicate vehicle second "+string(id)+" "+to_string(t));}
    gaps+=v.last>=0 && v.last+1!=t;
    int before=v.lane<0?-1:lanes[v.lane].edge;
    if(before>=0 && edge!=before) leave(v,l);
    if(l<0) ++unknown;
    if(edge>=0){
        int speed=hundred(field(line," speed=\""));
        int pos=hundred(field(line," pos=\""));
        auto type=field(line," type=\"");
        check(speed>=0 && (type=="passenger" || type=="freight"),"unexpected FCD speed/type");
        bool fresh=before!=edge;
        int j=lanes[l].j;
        if(fresh){
            ++events;
            reentry+=v.enter>=0;
            v.enter=t;
            v.still=0;v.lastStop=-1;v.enteredStop=v.changed=v.park=v.everStill=false;
            v.continuous=true;
            if(j>=0){
                int f=current(j);
                v.frag=f;
                v.eid=int(entries.size());
                // The same vehicle can enter several roads in one five-minute window.
                // Deduplicate snapshots of this entry only, across lanes and cycles.
                v.counted=v.strict=0;
                entries.push_back({t,l,int(v.mask),type=="freight"});
                if(stamp[f]!=t){stamp[f]=t;truth[f][1]=0;entered.push_back(f);}
                ++truth[f][0];++truth[f][1];
                each(v.mask,[&](int g){
                    ++obs[g][f].x;
                    ++tickN[f*G+g];
                });
            }
        }else{
            if(v.last+1!=t) v.continuous=false;
            if(l!=v.lane){v.changed=true;v.park=false;}
        }
        if(v.mask) observations+=__builtin_popcount(v.mask);
        state(v.mask,t,edge,[&](State& z){
            z.in+=fresh;z.end+=t%300==299;
            ++z.count;z.sum+=speed;
        });
        if(j>=0){
            v.still=speed>30?0:(v.last+1==t && l==v.lane?v.still+1:1);
            v.everStill|=v.still>=3;
            see(v,l,pos,speed,type=="freight");
        }
    }
    v.last=t;v.lane=l;
}
void progress(long long bytes) {
    const char* path=getenv("SIGNAL_PROGRESS");
    string tmp=string(path)+".next";
    ofstream f(tmp);
    f<<"{\"second\":"<<t<<",\"xml_bytes\":"<<bytes<<",\"records\":"<<records
     <<",\"entries\":"<<events<<",\"observations\":"<<observations<<",\"controlled\":"<<entries.size()<<"}\n";
    f.close();check(bool(f) && !rename(tmp.c_str(),path),"progress");
    cout<<"second="<<t<<" xml_bytes="<<bytes<<" records="<<records<<" entries="<<events<<" observations="<<observations<<endl;
}
int main(int argc,char** argv) try {
    check(argc>=9,"scan lanes parts count train fcd tripinfo lists...");
    G=argc-7;
    check(G<=MAXG,"draws");
    train=string(argv[4])=="train";
    ifstream in(argv[1]);
    string name;
    Lane lane;
    while(in>>name>>lane.edge>>lane.j>>lane.length>>lane.unique>>lane.base>>lane.peak){
        check(indexOf.emplace(name,int(lanes.size())).second,"duplicate lane");
        lanes.push_back(lane);
    }
    slices.resize(lanes.size());
    parts.resize(stoi(argv[3]));
    ifstream pf(argv[2],ios::binary);
    pf.read((char*)parts.data(),parts.size()*sizeof(Part));
    check(bool(pf),"parts");
    for(int i=0;i<int(parts.size());++i){
        auto p=parts[i];
        if(int(at.size())<=p.j) at.resize(p.j+1);
        check(p.a==int(at[p.j].size()),"time coverage");
        at[p.j].resize(p.b,i);
    }
    for(auto& row:at) check(row.size()==DAY,"short day");
    stamp.assign(parts.size(),-1);
    truth.resize(parts.size());
    tickN.resize(parts.size()*G);
    states.resize(G+1,vector<State>(S*N));
    obs.resize(G,vector<Cell>(parts.size()));
    cars.reserve(600000);
    for(int g=0;g<G;++g){
        ifstream fi(argv[7+g]);
        string key;
        check(bool(getline(fi,key)) && key.find("vehicle_id")==0,"CSV");
        int total=0;
        while(getline(fi,key)){
            if(!key.empty() && key.back()=='\r') key.pop_back();
            Mask bit=1u<<g;
            check(!key.empty() && !(cars[key].mask&bit),"duplicate ID");
            cars[key].mask|=bit;
            ++total;
        }
        check(total>0,"empty list");
    }
    bool closed=false, frame=false;
    long long bytes=stream(argv[5], [&](const char* s,long long offset){
        if(!strncmp(s,"<timestep ",10)){
            check(!frame && hundred(field(s," time=\""))==100*(t+1) && ++t<DAY,"FCD clock");
            frame=true;
            if(t%600==0) progress(offset);
            if(strstr(s,"/>")) frame=false;
        }else if(!strncmp(s,"<vehicle ",9)){
            check(frame,"vehicle outside frame");
            visit(s);
        }else if(!strncmp(s,"</timestep>",11)){
            check(frame,"end frame");
            finishSecond();frame=false;
        }else if(!strncmp(s,"</fcd-export>",13)) closed=true;
    });
    check(closed && !frame && t==DAY-1,"incomplete FCD");
    progress(bytes);
    // Arrival is read only after all visible evidence and actions' source features are complete.
    stream(argv[6], [&](const char* s,long long){
        if(strncmp(s,"<tripinfo ",10)) return;
        auto it=cars.find(string(field(s," id=\"")));
        if(it==cars.end()) return;
        Car& v=it->second;
        check(!v.arrived,"duplicate tripinfo");
        v.arrived=true;
        double a=stod(string(field(s," arrival=\"")));
        if(v.lane>=0 && lanes[v.lane].edge>=0 && a>=0 && stod(string(field(s," depart=\"")))>=0){
            state(v.mask,min(int(a),DAY-1),lanes[v.lane].edge,[](State& row){++row.out;});
        }
    });
    for(auto& kv:cars) check(kv.second.arrived && kv.second.last>=0,"unmatched trip/list");
    for(int g=0;g<=G;++g) dump("state"+to_string(g),states[g]);
    for(int g=0;g<G;++g) dump("obs"+to_string(g),obs[g]);
    dump("truth",truth);dump("entries",entries);dump("stops",stops);dump("queue",witnesses);dump("hist",hist);
    ofstream qc("scan.json");
    qc<<"{\"seconds\":"<<t+1<<",\"records\":"<<records<<",\"entries\":"<<events
      <<",\"observations\":"<<observations<<",\"duplicates\":"<<duplicates<<",\"gaps\":"<<gaps
      <<",\"unknown\":"<<unknown<<",\"after_first\":"<<reentry<<",\"xml_bytes\":"<<bytes<<"}\n";
    qc.close();check(bool(qc),"scan metadata");
    return 0;
} catch(const exception& error){
    cerr<<"second="<<t<<" "<<error.what()<<endl;
    return 1;
}
