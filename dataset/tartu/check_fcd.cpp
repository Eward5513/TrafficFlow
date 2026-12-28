// Read the actual gzipped SUMO XML with Expat. One resident route per inserted ID.
#include <expat.h>
#include <zlib.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace std;
constexpr int END = 86400;
struct Vehicle {
    int depart, until, next, seen = 0, last = -1;
    int stationary = 0;
    string stoppedOn;
    size_t index = 0;
    vector<string> route;
    vector<int> exits;
    vector<pair<int,int>> gaps;
};
struct Lane {
    string edge;
    vector<pair<string,string>> movements;
    double length = -1;
    long long observations = 0, halted = 0;
    int longest = 0, end = -1;
    string car, nextEdge;
};
struct Census {
    string prefix;
    unordered_map<string,Vehicle> fleet;
    unordered_map<string,Lane> lanes;
    array<int, END> expected{};
    int t = -1, count = 0, depth = 0, empty = 0, first = -1, bound = 0, before = 0;
    long long total = 0, internal = 0, stopped = 0, gaps = 0, absent = 0, crossed = 0;
    int bad = 0, temporal = 0, routeMismatch = 0;
    bool closed = false;
    XML_Parser parser;
    string error;
    ofstream anomalies;
    void issue(string kind, string id, string info) {
        ++bad;
        if (bad <= 2000) anomalies << t << "\t" << kind << "\t" << id << "\t" << info << '\n';
    }
};

static void check(bool valid, const char* msg) {
    if (!valid) throw runtime_error(msg);
}
static double number(string_view s) {
    double v;
    auto r = from_chars(s.data(),s.data()+s.size(),v);
    check(r.ec==errc{} && r.ptr==s.data()+s.size() && isfinite(v),"bad number");
    return v;
}
static void load(Census& c, const string& folder) {
    ifstream counts(folder+"/counts.txt"), lanes(folder+"/lanes.tsv"), life(folder+"/life.tsv");
    string line, id, key, a, b;
    for (int& v:c.expected) check(bool(counts>>v) && v>=0,"counts");
    check(!(counts>>line),"extra counts");
    while (getline(lanes,line)) {
        istringstream row(line);
        row>>key;
        auto& lane = c.lanes[key];
        row>>lane.edge;
        while (row>>a>>b) lane.movements.emplace_back(a,b);
    }
    ifstream lengths(folder+"/lane_lengths.tsv");
    if (lengths) {
        double length;
        size_t n=0;
        while (lengths>>key>>length) {
            auto& l=c.lanes.at(key);
            check(length>0 && l.length<0,"invalid or repeated lane bound");
            l.length=length;
            ++n;
        }
        check(n==c.lanes.size(),"lane length coverage");
    }
    while (getline(life,line)) {
        istringstream row(line);
        string gap, seq, times;
        getline(row,id,'\t');
        check(id.size()==c.prefix.size()+9 && id.compare(0,c.prefix.size(),c.prefix)==0 &&
              !c.fleet.count(id),"daily identity");
        auto& v = c.fleet[id];
        row>>v.depart>>v.until>>gap;
        check(row.get()=='\t',"life record");
        getline(row,seq,'\t');
        getline(row,times);
        if (v.until==-1) v.until=END;
        v.next=v.depart;
        if (gap!="-") {
            istringstream stream(gap);
            int i,j;
            char op;
            while (stream>>i>>op>>j) {
                check(op=='-' && i>=v.depart && j>=i && j<=v.until,"gap bounds");
                v.gaps.emplace_back(i,j);
                c.absent+=j-i;
                if (j>i) c.gaps++;
                if (stream.peek()==',') stream.get();
            }
        }
        istringstream edges(seq), exits(times);
        while (edges>>a) v.route.push_back(a);
        int sec;
        while (exits>>sec) v.exits.push_back(sec);
        check(!v.route.empty() && v.exits.size()<=v.route.size(),"route cardinality");
    }
    check(!c.fleet.empty() && !c.lanes.empty(),"missing catalog");
}

static int afterTeleport(const Vehicle& v,int t) {
    for (const auto& g:v.gaps) if (g.first<=t && t<g.second) t=g.second;
    return t;
}
static void observe(Census& c,const char** at) {
    string_view id, key, type;
    double speed = -1, position = 0, angle = 0;
    unsigned fields=0;
    for (;*at;at+=2) {
        string_view attr=at[0],value=at[1];
        if (attr=="id") id=value;
        else if (attr=="lane") key=value;
        else if (attr=="type") type=value;
        else if (attr=="speed") {
            speed=number(value);
            check(speed>=0,"negative speed");
            if (speed==0) c.stopped++;
            fields|=1;
        } else if (attr=="angle") { angle=number(value); fields|=2; }
        else if (attr=="x") { number(value); fields|=4; }
        else if (attr=="y") { number(value); fields|=8; }
        else if (attr=="pos") { position=number(value); fields|=16; }
    }
    check(fields==31 && !id.empty() && !key.empty() && !type.empty(),"missing vehicle field");
    auto car=c.fleet.find(string(id));
    auto lane=c.lanes.find(string(key));
    check(car!=c.fleet.end() && lane!=c.lanes.end(),"unknown daily vehicle or lane");
    auto& v=car->second;
    auto& l=lane->second;
    if (l.length>=0 && (position<0 || position>l.length+0.011 || angle<0 || angle>360 ||
                       type!="DEFAULT_VEHTYPE"))
        c.issue("lane_value",car->first,string(key)+" "+to_string(position)+" "+to_string(angle)+" "+string(type));
    ++l.observations;
    if (v.last+1!=c.t || speed>=0.1 || key!=v.stoppedOn) v.stationary=0;
    check(c.t!=v.last,"duplicate vehicle");
    v.last=c.t;
    v.seen++;
    c.total++;
    c.count++;
    int next=afterTeleport(v,v.next);
    if (c.t!=next || c.t>=v.until) {
        c.temporal++;
        c.issue("clock",car->first,to_string(next)+" "+to_string(v.until));
    }
    v.next=c.t+1;
    size_t prev=v.index;
    while (v.index<v.exits.size() && v.exits[v.index]<=c.t) ++v.index;
    if (v.index>prev+1) c.crossed+=v.index-prev-1;
    size_t i=v.index;
    if (speed<0.1) {
        ++l.halted;
        v.stoppedOn=key;
        if (++v.stationary>l.longest) {
            l.longest=v.stationary;
            l.end=c.t;
            l.car=id;
            l.nextEdge=i+1<v.route.size()?v.route[i+1]:"-";
        }
    }
    bool inner=l.edge[0]==':';
    if (inner) c.internal++;
    // SUMO 1.4 updates an exit when leaving an internal lane of the same approach.
    // For an unfinished internal movement the last such update can still be pending.
    auto link=[&](size_t k) {
        if (k+1>=v.route.size()) return false;
        for (const auto& m:l.movements)
            if (m.first==v.route[k] && m.second==v.route[k+1]) return true;
        return false;
    };
    bool normal=i<v.route.size() && (inner?link(i):v.route[i]==l.edge);
    if (!normal && inner && i>0 && (i==v.exits.size() || !v.gaps.empty())) normal=link(i-1);
    if (!normal) {
        c.routeMismatch++;
        c.issue("edge",car->first,string(key)+" "+to_string(i)+" "+
                (i<v.route.size()?v.route[i]:"end"));
    }
}

static void XMLCALL startElement(void* data,const char* tag,const char** at) {
    auto& c=*static_cast<Census*>(data);
    try {
        string_view name(tag);
        if (c.depth==0) check(name=="fcd-export","root");
        else if (c.depth==1) {
            check(name=="timestep" && ++c.t<END,"frame count");
            bool found=false;
            for (;*at;at+=2) if (string_view(at[0])=="time") found=number(at[1])==c.t;
            check(found,"frame time");
            c.count=0;
        } else {
            check(c.depth==2 && name=="vehicle","unexpected element");
            observe(c,at);
        }
        ++c.depth;
    } catch (const exception& e) {
        c.error=e.what();
        XML_StopParser(c.parser,XML_FALSE);
    }
}
static void XMLCALL endElement(void* data,const char*) {
    auto& c=*static_cast<Census*>(data);
    if (--c.depth==1) {
        if (c.count!=c.expected[c.t]) c.issue("count","-",to_string(c.count)+" "+to_string(c.expected[c.t]));
        if (c.count==0) ++c.empty;
        if (c.t==0) c.first=c.count;
        if (c.t%300==0) ++c.bound;
        if (c.t%300==299) ++c.before;
        if (c.t%7200==7199) cerr<<c.t<<" seconds, "<<c.total<<" vehicles, "<<c.bad<<" discrepancies\n";
    } else if (c.depth==0) c.closed=true;
}

int main(int argc,char** argv) {
    Census c;
    try {
        check(argc==5 || argc==6,"arguments: YYYYMMDD quality_dir xml.gz anomalies [lane_counts]");
        c.prefix="veh_"+string(argv[1])+"_";
        c.anomalies.open(argv[4]);
        check(c.anomalies.is_open(),"anomalies");
        load(c,argv[2]);
        gzFile g=gzopen(argv[3],"rb");
        check(g!=nullptr && gzbuffer(g,1<<20)==0 && !gzdirect(g),"gzip header");
        c.parser=XML_ParserCreate("UTF-8");
        check(c.parser!=nullptr,"parser");
        XML_SetUserData(c.parser,&c);
        XML_SetElementHandler(c.parser,startElement,endElement);
        vector<char> buf(1<<20);
        for (;;) {
            int n=gzread(g,buf.data(),buf.size());
            check(n>=0,"gzip CRC or read");
            if (XML_Parse(c.parser,buf.data(),n,n==0)!=XML_STATUS_OK)
                throw runtime_error(c.error.empty()?XML_ErrorString(XML_GetErrorCode(c.parser)):c.error);
            if (n==0) break;
        }
        check(gzeof(g) && gzclose(g)==Z_OK && c.closed && c.t==END-1,"truncated file");
        XML_ParserFree(c.parser);
        int observed=0;
        for (auto& pair:c.fleet) {
            auto& v=pair.second;
            if (v.seen>0) ++observed;
            if (!v.seen || afterTeleport(v,v.next)!=v.until)
                c.issue("last",pair.first,to_string(v.next)+" "+to_string(v.until));
        }
        if (argc==6) {
            vector<string> keys;
            for (const auto& p:c.lanes) keys.push_back(p.first);
            sort(keys.begin(),keys.end());
            ofstream lanes(argv[5]);
            lanes<<"lane\tedge\trecords\thalted\tlongest\tend\tvehicle\tnext\n";
            for (const auto& k:keys) {
                const auto& l=c.lanes.at(k);
                lanes<<k<<'\t'<<l.edge<<'\t'<<l.observations<<'\t'<<l.halted<<'\t'
                     <<l.longest<<'\t'<<l.end<<'\t'<<l.car<<'\t'<<l.nextEdge<<'\n';
            }
            lanes.close();
            check(bool(lanes),"lane counts write");
        }
        cout<<"{\"frames\":"<<c.t+1<<",\"start\":0,\"end\":"<<c.t
            <<",\"records\":"<<c.total<<",\"unique\":"<<observed<<",\"inserted\":"<<c.fleet.size()
            <<",\"internal\":"<<c.internal<<",\"external\":"<<c.total-c.internal
            <<",\"stopped\":"<<c.stopped<<",\"empty_frames\":"<<c.empty
            <<",\"first_count\":"<<c.first<<",\"last_count\":"<<c.count
            <<",\"boundaries\":"<<c.bound<<",\"window_ends\":"<<c.before
            <<",\"teleport_gaps\":"<<c.gaps<<",\"teleport_seconds\":"<<c.absent
            <<",\"multiple_exits_extra\":"<<c.crossed<<",\"unexpected_time\":"<<c.temporal
            <<",\"off_path\":"<<c.routeMismatch<<",\"errors\":"<<c.bad
            <<",\"unknown_lane\":0,\"duplicates\":0,\"bad_fields\":0,\"xml_closed\":true,\"crc\":true}\n";
        return c.bad==0?0:1;
    } catch (const exception& e) {
        cerr<<"FCD step "<<c.t<<": "<<e.what()<<'\n';
        return 2;
    }
}
