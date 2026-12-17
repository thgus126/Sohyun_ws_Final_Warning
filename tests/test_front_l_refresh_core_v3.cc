#include "front_l_refresh_core_v3.h"
#include <cassert>
#include <iostream>
int main(int argc,char** argv){
    e4dl::Row first{},next{},other{},e2{};
    first.evidence="E4";first.version=1;first.observationMs=1000;first.freshnessMs=2000;
    next=first;next.version=2;other=next;other.evidence="E2";e2.evidence="E2";
    assert(e4dl::Supersedes(next,first));assert(!e4dl::Supersedes(first,next));assert(!e4dl::Supersedes(other,first));
    assert(e4dl::Expiry(first,500)==2000);assert(e4dl::Expiry(e2,500)==500);
    assert(e4dl::DisplayDecision(first,1500,0)=="DISPLAYED");
    assert(e4dl::DisplayDecision(first,1500,2)=="STALE_OUT_OF_ORDER");
    assert(e4dl::DisplayDecision(first,2001,0)=="STALE_EXPIRED");
    assert(e4dl::Selected("E0","NO_E4")&&e4dl::Selected("E1","NO_E4"));
    assert(e4dl::Selected("E4","FRONT_L"));
    assert(!e4dl::Selected("E4","NO_E4"));
    assert(!e4dl::Selected("E4_LEFT","FRONT_L"));
    bool rejected=false;
    try { e4dl::Selected("E4","BOTH"); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);
    auto d=e4dl::ComputeDeadline(35000,1000,100/3.6,.8,1,25,1.5);
    assert(std::abs(d.verificationMs-50238.888888889)<1e-6);
    if(argc>1){auto rows=e4dl::Load(argv[1],35000);assert(!rows.empty());std::cout<<"schedule_rows="<<rows.size()<<"\n";}
    std::cout<<"PASS_FRONT_L_REFRESH_CONTRACT_NOT_NS3_EXECUTION\n";
}

