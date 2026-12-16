#include "e4_downlink_core_v1.h"
#include <cassert>
#include <iostream>
int main(int argc,char** argv){
    auto d=e4dl::ComputeDeadline(35000,1000,100/3.6,.8,1,25,1.5);
    assert(std::abs(d.verificationMs-50238.888888889)<1e-6);
    auto expired=e4dl::ComputeDeadline(35000,400,100/3.6,.8,1,25,1.5);
    assert(expired.verificationMs<35000&&expired.marginM<0);
    assert(e4dl::Selected("E0","NO_E4")&&e4dl::Selected("E1","NO_E4"));
    assert(!e4dl::Selected("E4_LEFT","RIGHT")&&e4dl::Selected("E4_RIGHT","RIGHT"));
    assert(e4dl::FragmentCount(1184,1200)==1&&e4dl::FragmentCount(1185,1200)==2);
    bool rejected=false;try{e4dl::ComputeDeadline(0,100,0,.8,1,25,1);}catch(const std::exception&){rejected=true;}assert(rejected);
    rejected=false;try{e4dl::Number("nan");}catch(const std::exception&){rejected=true;}assert(rejected);
    if(argc>1){auto rows=e4dl::Load(argv[1],35000);assert(!rows.empty());std::cout<<"schedule_rows="<<rows.size()<<"\n";}
    std::cout<<"PASS_CORE_KINEMATICS_AND_CONTRACT_NOT_NS3_SIMULATION\n";
}
