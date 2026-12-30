// Streaming scanner for the SHA-locked SUMO 1.4 XML releases. Each cell has
// 70 sampling groups plus the full population. Membership is a list of indices.
#include <bits/stdc++.h>
#include <zlib.h>
using namespace std;

static void check(bool ok, const string& msg) {
    if (!ok) throw runtime_error(msg);
}
static string_view attr(string_view line, string_view key, bool optional=false) {
    auto p=line.find(key);
    if (p==string_view::npos) {
        if (optional) return "-1";
        throw runtime_error("missing "+string(key)+" in "+string(line));
    }
    p+=key.size();
    auto q=line.find('"',p);
    if (q==string_view::npos) throw runtime_error("missing quote");
    return line.substr(p,q-p);
}
static double number(string_view s) {
    double d=0;
    auto r=from_chars(s.data(),s.data()+s.size(),d);
    if (r.ec!=errc{} || r.ptr!=s.data()+s.size() || !isfinite(d))
        throw runtime_error("number "+string(s));
    return d;
}
static int seconds_of(string_view s) {
    double t=number(s);
    check(t>=-1 && t<=86400 && floor(t)==t,"invalid time");
    return int(t);
}

struct Trip {
    string id;
    int dep, arr, planned, next, prev=-1, since=-1, lane=-1, last_ext=-1;
    bool route_ok=false;
    vector<int> groups, route, exits, first;
    size_t index=0;
    int external=0;
};
struct Lane {
    int col, serial;
    vector<pair<int,int>> links;
};
struct Cell {
    double sum=0;
    int32_t count=0, in=0, out=0, end=0;
};
static_assert(sizeof(Cell)==24);
constexpr int G=71, ALL=70;
static ofstream out(const string &name) {
    ofstream f(name,ios::binary);
    f.exceptions(ios::badbit|ios::failbit);
    return f;
}

int main(int argc, char **argv) try {
    check(argc==4,"usage: scanner plan vehroute fcd");
    unordered_map<string,int> edge;
    vector<string> names;
    ifstream roads("roads.txt");
    string s;
    while (roads>>s) {
        edge.emplace(s,names.size());
        names.push_back(s);
    }
    const int n=names.size();
    unordered_map<string,Lane> lanes;
    ifstream lane_file("lanes.txt");
    string line, id, a,b;
    while (getline(lane_file,line)) {
        istringstream row(line);
        int col;
        row>>id>>col;
        Lane l{col,int(lanes.size()),{}};
        while (row>>a>>b) l.links.emplace_back(edge.at(a),edge.at(b));
        lanes.emplace(id,l);
    }
    unordered_map<string_view,const Lane*> lookup;
    for (auto &[k,v]:lanes) lookup.emplace(k,&v);
    ifstream roster("roster.tsv");
    vector<Trip> trips;
    string mask;
    int d,r,p;
    while (roster>>id>>d>>r>>p>>mask) {
        Trip t{};
        t.id=id; t.next=t.dep=d; t.arr=r; t.planned=p;
        check(mask.size()==ALL,"bad membership");
        for (int j=0;j<ALL;++j) if (mask[j]=='1') t.groups.push_back(j);
        t.groups.push_back(ALL);
        trips.push_back(move(t));
    }
    unordered_map<string_view,int> positions;
    positions.reserve(trips.size());
    for (size_t j=0;j<trips.size();++j) positions.emplace(trips[j].id,j);
    check(n>0 && positions.size()==trips.size() && !trips.empty(),"empty or duplicate roster");
    ifstream plan(argv[1]);
    while (getline(plan,line)) if (line.find("<vehicle ")!=string::npos) {
        auto &t=trips.at(positions.at(attr(line," id=\"")));
        check(t.planned==seconds_of(attr(line," depart=\"")) && t.route.empty(),t.id);
        istringstream seq(string(attr(line," edges=\"")));
        while (seq>>s) t.route.push_back(edge.at(s));
        check(!t.route.empty(),t.id);
    }
    ifstream hist(argv[2]);
    int pos=-1;
    while (getline(hist,line)) {
        if (line.find("<vehicle ")!=string::npos) {
            pos=positions.at(attr(line," id=\""));
            auto &t=trips.at(pos);
            check(!t.route_ok && t.dep==seconds_of(attr(line," depart=\"")) &&
                  t.arr==seconds_of(attr(line," arrival=\"",true)),t.id);
        } else if (line.find("<route ")!=string::npos) {
            auto &t=trips.at(pos);
            istringstream seq(string(attr(line," edges=\""))), times(string(attr(line," exitTimes=\"")));
            size_t printed=0;
            while (seq>>s) check(edge.at(s)==t.route.at(printed++),t.id);
            while (times>>s) {
                int stamp=seconds_of(s);
                check(stamp>=t.dep && stamp<86400 && (t.exits.empty()||stamp>=t.exits.back()),t.id);
                t.exits.push_back(stamp);
            }
            size_t k=t.exits.size();
            if (printed!=k) {
                check(t.arr<0 && printed<k && k<t.route.size() &&
                      find(t.route.begin(),t.route.end(),t.route[k])==t.route.begin()+printed,t.id);
            }
            check(t.arr<0 ? k<=t.route.size() :
                  (k==t.route.size() && k>0 && t.exits.back()==t.arr),t.id);
            t.first.assign(t.route.size(),-1);
            t.route_ok=true;
            pos=-1;
        }
    }
    for (auto &t:trips) check(t.route_ok && !t.route.empty(),t.id);
    cerr<<"routes "<<trips.size()<<endl;

    vector<Cell> data(size_t(288)*n*G);
    auto cell=[&](int sec, int col) { return &data[(size_t(sec/300)*n+col)*G]; };
    auto visits=out("visits.bin"), frames=out("frames.tsv"), cases=out("cases.tsv");
    auto multi=out("multiple.tsv"), mismatch=out("route_difference.tsv");
    auto summary=out("counts.tsv"), trip_counts=out("external.bin");
    cases<<"kind\tsecond\tvehicle_id\tlane\n";
    multi<<"second\tvehicle_id\tfrom\tintermediate\tto\tobserved_lane\n";
    mismatch<<"second\tvehicle_id\tedge_id\tvisible_second\tsame_second_exit\tend_internal\n";
    frames<<"second\toffset\tcount\texternal\n";
    set<string> example;
    auto note=[&](const char *kind,int sec,const Trip &t,string_view lane) {
        if (example.insert(kind).second) cases<<kind<<'\t'<<sec<<'\t'<<t.id<<'\t'<<lane<<'\n';
    };
    auto visit=[&](int j,int sec) {
        const auto &t=trips[j];
        int32_t part[3]={j,t.prev,sec-t.since};
        visits.write(reinterpret_cast<char*>(part),sizeof part);
    };
    long long rows=0, stopped=0, inner=0, extra=0, changes=0, same=0, zero_ext=0;
    long long direct=0, to_internal=0, from_internal=0, departed=0, arrived=0;
    int sec=-1, count=0, ext=0, empty=0, ends=0;
    long long offset=0, frame_offset=0;
    bool closed=false;
    gzFile input=gzopen(argv[3],"rb");  // transparent plaintext or concatenated gzip
    check(input,"opening FCD");
    gzbuffer(input,1<<20);
    char buf[16384];
    auto finish=[&]() {
        if (sec<0) return;
        frames<<sec<<'\t'<<frame_offset<<'\t'<<count<<'\t'<<ext<<'\n';
        if (count==0) ++empty;
        if (sec%300==299) ++ends;
        if (sec%3600==3599) cerr<<"seconds "<<sec+1<<" rows "<<rows<<endl;
    };
    while (gzgets(input,buf,sizeof buf)) {
        string_view l(buf);
        auto off=offset;
        offset+=l.size();
        if (l.size()==sizeof(buf)-1) throw runtime_error("overlength FCD record");
        if (l.find("<vehicle ")==string_view::npos) {
            if (l.find("<timestep ")!=string_view::npos) {
                finish();
                ++sec; count=ext=0; frame_offset=off;
                check(sec<86400 && seconds_of(attr(l," time=\""))==sec,"clock");
            }
            if (l.find("</fcd-export>")!=string_view::npos) closed=true;
            continue;
        }
        int j=positions.at(attr(l," id=\""));
        auto &t=trips[j];
        auto raw=attr(l," lane=\"");
        const auto &lane=*lookup.at(raw);
        int col=lane.col;
        double speed=number(attr(l," speed=\""));
        if (sec!=t.next || (t.arr>=0 && sec>=t.arr) || speed<0)
            throw runtime_error("clock/speed "+t.id+" "+to_string(sec));
        ++t.next; ++count; ++rows;
        if (speed==0) { ++stopped; if (col>=0) {++zero_ext; note("zero",sec,t,raw);} }
        // Independent itinerary check. No exitTimes event feeds the cells.
        size_t prev=t.index;
        while (t.index<t.exits.size() && t.exits[t.index]<=sec) ++t.index;
        size_t k=t.index;
        auto link=[&](size_t x) {
            if (x+1>=t.route.size()) return false;
            for (auto [u,v]:lane.links) if (t.route[x]==u && t.route[x+1]==v) return true;
            return false;
        };
        bool valid=col<0 ? (link(k) || (k>0 && k==t.exits.size() && link(k-1))) :
                          (k<t.route.size() && t.route[k]==col);
        if (!valid) throw runtime_error("off route "+t.id+" "+to_string(sec)+" "+string(raw));
        for (size_t h=prev+1;h<k;++h) {
            ++extra;
            multi<<sec<<'\t'<<t.id<<'\t'<<names[t.route[h-1]]<<'\t'<<names[t.route[h]]
                 <<'\t'<<names.at(t.route.at(h+1))<<'\t'<<raw<<'\n';
            note("multiple",sec,t,raw);
        }
        if (col!=t.prev) {
            if (t.prev>=0) {
                Cell *c=cell(sec,t.prev);
                for (int m:t.groups) ++c[m].out;
                visit(j,sec);
                if (col<0) ++to_internal;
                else ++direct;
            }
            if (col>=0) {
                Cell *c=cell(sec,col);
                for (int m:t.groups) ++c[m].in;
                if (t.last_ext<0) ++departed;
                else if (t.prev<0) {
                    ++from_internal;
                    if (col==t.last_ext) { ++same; note("same_edge_reentry",sec,t,raw); }
                }
                t.last_ext=col; t.since=sec;
            }
        } else if (col>=0 && lane.serial!=t.lane) {
            ++changes;
            note("lane_change",sec,t,raw);
        }
        t.prev=col; t.lane=lane.serial;
        if (col<0) {
            ++inner;
            note("internal",sec,t,raw);
        } else {
            if (t.first[k]<0) t.first[k]=sec;
            ++t.external; ++ext;
            Cell *c=cell(sec,col);
            for (int m:t.groups) {
                ++c[m].count;
                c[m].sum+=speed;
                if (sec%300==299) ++c[m].end;
            }
        }
        if (sec==86399) note("unfinished",sec,t,raw);
    }
    finish();
    check(gzclose(input)==Z_OK && closed && sec==86399 && ends==288,"incomplete FCD");
    int last_inner=0, completed=0;
    vector<int32_t> route_flow(288*n);
    for (int j=0;j<int(trips.size());++j) {
        auto &t=trips[j];
        check(t.next==(t.arr<0 ? 86400:t.arr) && t.next>t.dep,t.id);
        trip_counts.write(reinterpret_cast<char*>(&t.external),4);
        if (t.arr>=0) ++completed;
        if (t.prev>=0) {
            visit(j,t.next);
            if (t.arr>=0) {
                Cell *c=cell(t.arr,t.prev);
                for (int m:t.groups) ++c[m].out;
                ++arrived;
            }
        } else if (t.arr<0) ++last_inner;
        for (size_t k=0;k<t.route.size() && k<=t.exits.size();++k) {
            int at=k ? t.exits[k-1]:t.dep;
            bool pending=t.arr<0 && t.prev<0 && k==t.exits.size() && t.first[k]<0;
            bool instant=k<t.exits.size() && at==t.exits[k];
            ++route_flow[(at/300)*n+t.route[k]];
            if (at!=t.first[k])
                mismatch<<at<<'\t'<<t.id<<'\t'<<names[t.route[k]]<<'\t'<<t.first[k]
                        <<'\t'<<instant<<'\t'<<pending<<'\n';
        }
    }
    out("route.bin").write(reinterpret_cast<char*>(route_flow.data()),route_flow.size()*4);
    out("cells.bin").write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(Cell));
    for (auto [key,value]:map<string,long long>{
        {"frames",sec+1},{"records",rows},{"stopped",stopped},{"external",rows-inner},
        {"internal",inner},{"empty_frames",empty},{"inserted",trips.size()},{"arrived",completed},
        {"running",trips.size()-completed},{"last_internal",last_inner},{"boundaries",ends},
        {"multiple_exits_extra",extra},{"same_road_lane_change",changes},{"zero_external",zero_ext},
        {"same_edge_reentry",same},{"departure_entry",departed},{"arrival_exit",arrived},
        {"direct_transition",direct},{"to_internal",to_internal},{"from_internal",from_internal}})
        summary<<key<<'\t'<<value<<'\n';
    return 0;
} catch (const exception &e) {
    cerr<<"failure: "<<e.what()<<endl;
    return 1;
}
