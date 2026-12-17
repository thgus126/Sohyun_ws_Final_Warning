#include "e4_refresh_core_v2.h"
#include <cassert>
#include <iostream>
int main(int argc,char** argv){
    e4dl::Row first{},next{},other{},e2{};
    first.evidence="E4_LEFT";first.version=1;first.observationMs=1000;first.freshnessMs=2000;
    next=first;next.version=2;other=next;other.evidence="E4_RIGHT";e2.evidence="E2";
    assert(e4dl::Supersedes(next,first));assert(!e4dl::Supersedes(first,next));assert(!e4dl::Supersedes(other,first));
    assert(e4dl::Expiry(first,500)==2000);assert(e4dl::Expiry(e2,500)==500);
    assert(e4dl::DisplayDecision(first,1500,0)=="DISPLAYED");
    assert(e4dl::DisplayDecision(first,1500,2)=="STALE_OUT_OF_ORDER");
    assert(e4dl::DisplayDecision(first,2001,0)=="STALE_EXPIRED");
    assert(e4dl::Selected("E0","NO_E4")&&e4dl::Selected("E1","NO_E4"));
    auto d=e4dl::ComputeDeadline(35000,1000,100/3.6,.8,1,25,1.5);
    assert(std::abs(d.verificationMs-50238.888888889)<1e-6);
    if(argc>1){auto rows=e4dl::Load(argv[1],35000);assert(!rows.empty());std::cout<<"schedule_rows="<<rows.size()<<"\n";}
    std::cout<<"PASS_REFRESH_CONTRACT_NOT_NS3_EXECUTION\n";
}
