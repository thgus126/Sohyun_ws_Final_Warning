#ifndef E4_REFRESH_CORE_V2_H
#define E4_REFRESH_CORE_V2_H
// Simulator-independent contract and kinematics. Unit-tested with the host C++ compiler.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace e4dl {
struct Deadline { double controlMs, verificationMs, stoppingDistanceM, marginM; };
inline Deadline ComputeDeadline(double triggerMs, double distanceM, double speedMps,
                                double decel, double reactionSec, double marginM, double readerSec) {
    for (double x : {triggerMs,distanceM,speedMps,decel,reactionSec,marginM,readerSec})
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite kinematic input");
    if (triggerMs<0 || distanceM<0 || speedMps<=0 || decel<=0 || reactionSec<0 || marginM<0 || readerSec<0)
        throw std::runtime_error("invalid kinematic input");
    double stop=speedMps*reactionSec+speedMps*speedMps/(2*decel)+marginM;
    double control=triggerMs+1000*(distanceM-stop)/speedMps;
    return {control,control-1000*readerSec,stop,distanceM-stop};
}
inline bool Selected(const std::string& id,const std::string& mode) {
    if (mode!="NO_E4" && mode!="LEFT" && mode!="RIGHT" && mode!="BOTH")
        throw std::runtime_error("unknown E4 baseline mode");
    if (id=="E4_LEFT") return mode=="LEFT" || mode=="BOTH";
    if (id=="E4_RIGHT") return mode=="RIGHT" || mode=="BOTH";
    return id=="E0" || id=="E1" || id=="E2" || id=="E3";
}
inline uint32_t FragmentCount(uint64_t bytes,uint32_t datagram) {
    if (!bytes || datagram<=16 || datagram>1400 || bytes>uint64_t(UINT32_MAX))
        throw std::runtime_error("invalid packet/byte count");
    return static_cast<uint32_t>((bytes+datagram-17)/(datagram-16));
}
inline std::vector<std::string> Split(const std::string& line) {
    if (line.find('"')!=std::string::npos || line.find('\r')!=std::string::npos)
        throw std::runtime_error("CSV must be unquoted LF contract");
    std::stringstream ss(line); std::string s; std::vector<std::string> out;
    while(std::getline(ss,s,','))out.push_back(s);
    if(!line.empty()&&line.back()==',')out.emplace_back();
    return out;
}
inline double Number(const std::string& s) {
    size_t n=0; double x=std::stod(s,&n);
    if(n!=s.size()||!std::isfinite(x))throw std::runtime_error("invalid finite numeric field");
    return x;
}
inline uint64_t Integer(const std::string& s) {
    if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid integer");
    return std::stoull(s);
}
struct Row {
    std::string id,evidence,availability,sha;
    uint32_t version,priority;
    double readyMs;
    uint64_t bytes;
    bool mandatory;
    double observationMs, freshnessMs;
};
inline bool IsRefresh(const Row& r){return r.evidence=="E4_LEFT"||r.evidence=="E4_RIGHT";}
inline double Expiry(const Row& r,double verificationMs){return IsRefresh(r)?r.freshnessMs:verificationMs;}
inline bool Supersedes(const Row& newer,const Row& older){return IsRefresh(newer)&&newer.evidence==older.evidence&&newer.version>older.version;}
inline std::string DisplayDecision(const Row& row,double receivedMs,uint32_t lastVersion){
    if(!IsRefresh(row)||!std::isfinite(receivedMs)||!std::isfinite(row.observationMs))throw std::runtime_error("invalid refresh display input");
    if(receivedMs>row.freshnessMs)return "STALE_EXPIRED";
    if(row.version<=lastVersion)return "STALE_OUT_OF_ORDER";
    return "DISPLAYED";
}
inline std::vector<Row> Load(const std::string& path,double triggerMs) {
    std::ifstream in(path); std::string line;
    const std::string expected="message_id,evidence_id,version,ready_sim_time_ms,payload_bytes,mandatory,priority,availability,payload_sha256,observation_sim_time_ms,freshness_expiry_sim_time_ms";
    if(!in || !std::getline(in,line) || line!=expected)throw std::runtime_error("invalid/missing E4 DL schedule: "+path);
    std::vector<Row> rows;std::set<std::string> ids;size_t e0=0,e1=0;
    while(std::getline(in,line)) {
        auto v=Split(line);if(v.size()!=11)throw std::runtime_error("invalid schedule column count");
        if(!ids.insert(v[0]).second||v[0].empty())throw std::runtime_error("duplicate/empty message id");
        if(!Selected(v[1],"BOTH"))throw std::runtime_error("unknown evidence type");
        bool required=v[1]=="E0"||v[1]=="E1";
        if(v[5]!=(required?"1":"0"))throw std::runtime_error("E0/E1 fixed rule mismatch");
        auto version=Integer(v[2]),priority=Integer(v[6]);
        if(!version||version>UINT32_MAX||priority>3)throw std::runtime_error("invalid version/priority");
        bool refresh=v[1]=="E4_LEFT"||v[1]=="E4_RIGHT";
        if(priority!=(v[1]=="E0"?0:v[1]=="E1"?1:refresh?3:2))throw std::runtime_error("invalid evidence priority");
        bool ready=v[7]=="READY";
        if(!ready&&v[7]!="MISSING_SYNC"&&v[7]!="TOO_SHORT_FOR_VIDEO")throw std::runtime_error("invalid availability");
        if(required&&!ready)throw std::runtime_error("mandatory evidence unavailable");
        double time=ready?Number(v[3]):std::numeric_limits<double>::quiet_NaN();
        uint64_t bytes=ready?Integer(v[4]):0;
        if(ready&&(time<triggerMs||!bytes||v[8].size()!=64||v[8].find_first_not_of("0123456789abcdef")!=std::string::npos))
            throw std::runtime_error("invalid ready evidence metadata");
        if(!ready&&(!v[3].empty()||!v[4].empty()||!v[8].empty()))throw std::runtime_error("fabricated missing evidence fields");
        double observed=std::numeric_limits<double>::quiet_NaN(),expiry=observed;
        if(refresh){
            expiry=Number(v[10]);
            if(ready){observed=Number(v[9]);if(observed>time||expiry<observed)throw std::runtime_error("invalid refresh timing");}
            else if(!v[9].empty())throw std::runtime_error("missing observation must be null");
        }else if(!v[9].empty()||!v[10].empty())throw std::runtime_error("unexpected freshness fields");
        rows.push_back({v[0],v[1],v[7],v[8],static_cast<uint32_t>(version),static_cast<uint32_t>(priority),time,bytes,required,observed,expiry});
        e0+=v[1]=="E0";e1+=v[1]=="E1";
    }
    if(e0!=1||e1!=1)throw std::runtime_error("one E0 and E1 anchor required");
    return rows;
}
} // namespace e4dl
#endif
