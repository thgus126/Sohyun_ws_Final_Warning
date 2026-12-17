// E4 multicamera DL transport baseline, ns-3.47. Network settings follow lte_railway_edge_v4.cc.
// Byte-accurate synthetic UDP bodies, NOT transmission/decoding of image content.
// No PPO, no oracle camera labels, no MEC. App priority is NOT a dedicated priority bearer.
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/lte-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "e4_refresh_core_v2.h"
#include <deque>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <set>
using namespace ns3;

static double NowMs(){return Simulator::Now().GetSeconds()*1000.;}
static void Optional(std::ostream& os,double x){if(std::isfinite(x))os<<x;}
static void OpenNew(std::ofstream& out,const std::string& path){
    if(std::filesystem::exists(path))throw std::runtime_error("refusing existing output: "+path);
    out.open(path);if(!out)throw std::runtime_error("cannot open output: "+path);
    out<<std::fixed<<std::setprecision(9);
}
class E4Header : public Header {
public:
    static TypeId GetTypeId(){static TypeId t=TypeId("ns3::E4RefreshFragmentV2").SetParent<Header>().AddConstructor<E4Header>();return t;}
    TypeId GetInstanceTypeId()const override{return GetTypeId();}
    uint32_t GetSerializedSize()const override{return 16;}
    void Serialize(Buffer::Iterator i)const override{i.WriteHtonU32(0x45344431);i.WriteHtonU32(message);i.WriteHtonU32(fragment);i.WriteHtonU32(count);}
    uint32_t Deserialize(Buffer::Iterator i)override{valid=i.ReadNtohU32()==0x45344431;message=i.ReadNtohU32();fragment=i.ReadNtohU32();count=i.ReadNtohU32();return 16;}
    void Print(std::ostream& o)const override{o<<message<<":"<<fragment<<"/"<<count;}
    uint32_t message=0,fragment=0,count=0;bool valid=true;
};
struct State {
    e4dl::Row row;bool selected=false,queued=false,canceled=false,sendFailed=false;
    uint32_t count=0,next=0;uint64_t tx=0,rx=0;std::set<uint32_t> received;
    std::string cancelReason="",displayStatus="NOT_DISPLAYED";
    double firstTx=std::numeric_limits<double>::quiet_NaN(),lastTx=std::numeric_limits<double>::quiet_NaN(),completeRx=std::numeric_limits<double>::quiet_NaN();
};
class Experiment {
public:
    std::vector<State> states;
    std::string mode,prefix;double triggerMs=35000,deadlineMs=0,stopSec=70,pacingMs=1,telemetryMs=5,windowMs=500;
    uint32_t datagram=1200;uint16_t cell=0;double rsrp=0,sinr=0;bool radioKnown=false,handover=false,resolved=false;
    Ptr<Node> train;Ptr<Socket> tx,rx;std::ofstream telemetry,handovers;
    std::ofstream refreshLog;
    uint32_t displayedVersion[2]={0,0};
    double displayedObservation[2]={NAN,NAN},displayedAt[2]={NAN,NAN};
    std::deque<std::pair<double,uint32_t>> recentRx;uint64_t rollingBytes=0,totalRx=0;
    EventId pumpEvent;
    void Resolve(double conflictX,double decel,double reaction,double margin,double reader){
        auto motion=train->GetObject<MobilityModel>();double distance=conflictX-motion->GetPosition().x;
        double speed=motion->GetVelocity().x;
        auto d=e4dl::ComputeDeadline(triggerMs,distance,speed,decel,reaction,margin,reader);
        deadlineMs=d.verificationMs;resolved=true;
        std::ofstream out;OpenNew(out,prefix+"resolved_scenario.json");
        out<<"{\"schema\":\"resolved_kinematics.v1\",\"formula\":\"constant_speed_constant_deceleration.v1\","
           <<"\"time_basis\":\"NS3_SIMULATION_ABSOLUTE_MS\",\"trigger_sim_time_ms\":"<<triggerMs
           <<",\"train_position_at_trigger_m\":"<<motion->GetPosition().x<<",\"conflict_point_m\":"<<conflictX
           <<",\"train_speed_mps\":"<<speed<<",\"brake_deceleration_mps2\":"<<decel<<",\"reaction_s\":"<<reaction
           <<",\"safety_margin_m\":"<<margin<<",\"reader_decision_s\":"<<reader
           <<",\"stopping_distance_m\":"<<d.stoppingDistanceM<<",\"stopping_margin_at_trigger_m\":"<<d.marginM
           <<",\"control_deadline_sim_time_ms\":"<<d.controlMs<<",\"verification_deadline_sim_time_ms\":"<<d.verificationMs
           <<",\"assumptions_status\":\"RESEARCH_SCENARIO_NOT_RAILWAY_STANDARD\"}\n";
    }
    void Install(Ptr<Node> server,Ptr<Node> receiver,Ipv4Address address){
        train=receiver;
        rx=Socket::CreateSocket(receiver,UdpSocketFactory::GetTypeId());
        if(rx->Bind(InetSocketAddress(Ipv4Address::GetAny(),6001))<0)throw std::runtime_error("DL bind failed");
        rx->SetRecvCallback(MakeCallback(&Experiment::Receive,this));
        tx=Socket::CreateSocket(server,UdpSocketFactory::GetTypeId());
        if(tx->Bind()<0||tx->Connect(InetSocketAddress(address,6001))<0)throw std::runtime_error("DL connect failed");
        OpenNew(telemetry,prefix+"downlink_telemetry.csv");
        telemetry<<"sim_time_ms,train_x_m,serving_cell,rsrp_trace_value,sinr_db,handover_active,app_queue_payload_bytes,rolling_evidence_dl_goodput_mbps,evidence_rx_payload_bytes,left_display_version,left_aoi_ms,left_update_gap_ms,right_display_version,right_aoi_ms,right_update_gap_ms\n";
        OpenNew(handovers,prefix+"handover.csv");handovers<<"sim_time_ms,event,source_cell,target_cell\n";
        OpenNew(refreshLog,prefix+"refresh_delivery.csv");refreshLog<<"message_id,evidence_id,version,complete_rx_sim_time_ms,observation_sim_time_ms,freshness_expiry_sim_time_ms,display_status\n";
        for(uint32_t i=0;i<states.size();++i){auto& s=states[i];
            s.selected=e4dl::Selected(s.row.evidence,mode);
            if(s.selected&&s.row.availability=="READY"){
                s.count=e4dl::FragmentCount(s.row.bytes,datagram);
                if(s.row.readyMs>=stopSec*1000)throw std::runtime_error("simulation ends before evidence ready");
                Simulator::Schedule(Seconds(s.row.readyMs/1000),&Experiment::Enqueue,this,i);
            }
        }
        Simulator::Schedule(Seconds(.1),&Experiment::Sample,this);
    }
    void Enqueue(uint32_t i){
        if(!resolved)throw std::runtime_error("deadline unresolved at evidence release");
        auto& s=states[i];
        // Supersede only unsubmitted remainder; packets already in LTE queues cannot be recalled.
        for(auto& older:states)if(e4dl::Supersedes(s.row,older.row)&&older.queued&&older.next<older.count&&!older.canceled){older.canceled=true;older.cancelReason="REPLACED_BY_NEWER_REFRESH";}
        if(!s.row.mandatory&&NowMs()>e4dl::Expiry(s.row,deadlineMs)){s.canceled=true;s.cancelReason=e4dl::IsRefresh(s.row)?"FRESHNESS_EXPIRED":"DEADLINE_EXPIRED";return;}
        s.queued=true;
        if(!pumpEvent.IsPending())pumpEvent=Simulator::ScheduleNow(&Experiment::Pump,this);
    }
    void Pump(){
        // Preemption is at application fragment boundaries. E0 must be submitted before E1/detail.
        bool e0Submitted=false;
        for(auto& s:states)if(s.row.evidence=="E0")e0Submitted=s.next==s.count&&s.count>0&&!s.sendFailed;
        int chosen=-1;
        for(uint32_t i=0;i<states.size();++i){auto& s=states[i];
            if(!s.queued||s.canceled||s.next>=s.count||s.sendFailed)continue;
            if(!s.row.mandatory&&NowMs()>e4dl::Expiry(s.row,deadlineMs)){s.canceled=true;s.cancelReason=e4dl::IsRefresh(s.row)?"FRESHNESS_EXPIRED":"DEADLINE_EXPIRED";continue;}
            if(s.row.evidence!="E0"&&!e0Submitted)continue;
            if(chosen<0||s.row.priority<states[chosen].row.priority||
                (s.row.priority==states[chosen].row.priority&&s.row.readyMs<states[chosen].row.readyMs))chosen=i;
        }
        if(chosen<0)return;
        auto& s=states[chosen];uint32_t body=static_cast<uint32_t>(std::min<uint64_t>(datagram-16,s.row.bytes-s.tx));
        auto packet=Create<Packet>(body);E4Header h;h.message=chosen;h.fragment=s.next;h.count=s.count;packet->AddHeader(h);
        int sent=tx->Send(packet);
        if(sent!=static_cast<int>(packet->GetSize())){s.sendFailed=true;}
        else{if(!std::isfinite(s.firstTx))s.firstTx=NowMs();s.lastTx=NowMs();s.tx+=body;++s.next;}
        pumpEvent=Simulator::Schedule(Seconds(pacingMs/1000),&Experiment::Pump,this);
    }
    void Receive(Ptr<Socket> socket){
        Address from;while(auto packet=socket->RecvFrom(from)){
            if(packet->GetSize()<16)throw std::runtime_error("invalid evidence packet");
            E4Header h;packet->RemoveHeader(h);
            if(!h.valid||h.message>=states.size())throw std::runtime_error("invalid evidence header");
            auto& s=states[h.message];
            if(h.count!=s.count||h.fragment>=s.count)throw std::runtime_error("fragment count mismatch");
            uint32_t expected=static_cast<uint32_t>(std::min<uint64_t>(datagram-16,s.row.bytes-uint64_t(h.fragment)*(datagram-16)));
            if(packet->GetSize()!=expected)throw std::runtime_error("fragment size mismatch");
            if(!s.received.insert(h.fragment).second)continue;
            s.rx+=expected;totalRx+=expected;recentRx.emplace_back(NowMs(),expected);rollingBytes+=expected;
            if(s.rx==s.row.bytes&&s.received.size()==s.count){
                s.completeRx=NowMs();
                if(e4dl::IsRefresh(s.row)){
                    int camera=s.row.evidence=="E4_LEFT"?0:1;
                    s.displayStatus=e4dl::DisplayDecision(s.row,NowMs(),displayedVersion[camera]);
                    if(s.displayStatus=="DISPLAYED"){displayedVersion[camera]=s.row.version;displayedObservation[camera]=s.row.observationMs;displayedAt[camera]=NowMs();}
                    refreshLog<<s.row.id<<","<<s.row.evidence<<","<<s.row.version<<","<<NowMs()<<","<<s.row.observationMs<<","<<s.row.freshnessMs<<","<<s.displayStatus<<"\n";
                }
            }
        }
    }
    void Sample(){
        while(!recentRx.empty()&&recentRx.front().first<NowMs()-windowMs){rollingBytes-=recentRx.front().second;recentRx.pop_front();}
        uint64_t queued=0;
        for(const auto& s:states)if(s.queued&&!s.canceled&&!s.sendFailed&&(!resolved||s.row.mandatory||NowMs()<=e4dl::Expiry(s.row,deadlineMs)))queued+=s.row.bytes-s.tx;
        telemetry<<NowMs()<<","<<train->GetObject<MobilityModel>()->GetPosition().x<<","<<cell<<",";
        if(radioKnown){telemetry<<rsrp;}
        telemetry<<",";
        if(radioKnown){telemetry<<sinr;}
        telemetry<<","<<handover<<","<<queued<<","<<double(rollingBytes)*8/(windowMs*1000)<<","<<totalRx;
        for(int c=0;c<2;++c){telemetry<<","<<displayedVersion[c]<<",";Optional(telemetry,NowMs()-displayedObservation[c]);telemetry<<",";Optional(telemetry,NowMs()-displayedAt[c]);}
        telemetry<<"\n";
        if(NowMs()+telemetryMs<stopSec*1000)Simulator::Schedule(Seconds(telemetryMs/1000),&Experiment::Sample,this);
    }
    void Finish(){
        std::ofstream out;OpenNew(out,prefix+"network_result.csv");
        out<<"message_id,evidence_id,version,availability,selected,ready_sim_time_ms,verification_deadline_sim_time_ms,first_tx_sim_time_ms,last_tx_sim_time_ms,complete_rx_sim_time_ms,payload_bytes,tx_payload_bytes,rx_payload_bytes,packets_tx,packets_rx,app_header_tx_bytes,status,deadline_met,observation_sim_time_ms,freshness_expiry_sim_time_ms,display_status,cancel_reason,freshness_met\n";
        for(const auto& s:states){
            std::string status=s.row.availability!="READY"?s.row.availability:!s.selected?"NOT_SELECTED":
                std::isfinite(s.completeRx)?"DELIVERED":s.sendFailed?"LOCAL_SEND_FAILED":
                s.canceled?(s.tx?"PARTIAL_CANCELED_DEADLINE":"CANCELED_DEADLINE"):
                s.tx?"INCOMPLETE_AT_SIM_END":"NOT_SENT_AT_SIM_END";
            out<<s.row.id<<","<<s.row.evidence<<","<<s.row.version<<","<<s.row.availability<<","<<s.selected<<",";
            Optional(out,s.row.readyMs);out<<","<<deadlineMs<<",";Optional(out,s.firstTx);out<<",";Optional(out,s.lastTx);out<<",";Optional(out,s.completeRx);
            out<<","<<s.row.bytes<<","<<s.tx<<","<<s.rx<<","<<s.next<<","<<s.received.size()<<","<<s.next*16<<","<<status<<",";
            if(s.selected&&s.row.availability=="READY"&&!e4dl::IsRefresh(s.row))out<<(std::isfinite(s.completeRx)&&s.completeRx<=deadlineMs?1:0);
            out<<",";Optional(out,s.row.observationMs);out<<",";Optional(out,s.row.freshnessMs);out<<","<<s.displayStatus<<","<<s.cancelReason<<",";
            if(s.selected&&s.row.availability=="READY"&&e4dl::IsRefresh(s.row))out<<(s.displayStatus=="DISPLAYED"?1:0);
            out<<"\n";
        }
        telemetry.flush();handovers.flush();refreshLog.flush();tx->Close();rx->Close();
    }
};
static std::unique_ptr<Experiment> run;
static void Radio(std::string,uint16_t cell,uint16_t,double rsrp,double sinr,uint8_t){
    run->cell=cell;run->radioKnown=std::isfinite(rsrp)&&sinr>0;run->rsrp=rsrp;run->sinr=sinr>0?10*std::log10(sinr):0;
}
static void HoStart(std::string,uint64_t,uint16_t cell,uint16_t,uint16_t target){run->handover=true;run->handovers<<NowMs()<<",START,"<<cell<<","<<target<<"\n";}
static void HoEnd(std::string,uint64_t,uint16_t cell,uint16_t){run->handover=false;run->handovers<<NowMs()<<",END_OK,"<<cell<<","<<cell<<"\n";}

int main(int argc,char** argv){
    std::string scheduleCsv,outputPrefix,e4Mode="NO_E4",backgroundRate="20Mbps";
    double simTime=70,triggerMs=35000,trainSpeedKmh=100,trainStartX=-300,enbDistance=1200,conflictPointX=1672.222222222,
        decel=.8,reactionSec=1,safetyMarginM=25,readerSec=1.5,pacingMs=1,telemetryMs=5,windowMs=500,wireDelayMs=5;
    uint32_t seed=12345,runNumber=1,datagram=1200,bandwidthRb=50;bool backgroundEnabled=true;
    CommandLine cmd(__FILE__);
    cmd.AddValue("scheduleCsv","Prepared absolute simulation-time schedule",scheduleCsv);
    cmd.AddValue("outputPrefix","New run directory with trailing slash",outputPrefix);
    cmd.AddValue("e4Mode","NO_E4 LEFT RIGHT BOTH (fixed research baselines)",e4Mode);
    cmd.AddValue("simTime","Simulation stop seconds",simTime);cmd.AddValue("triggerMs","Absolute event trigger ms",triggerMs);
    cmd.AddValue("trainSpeedKmh","Constant scenario train speed",trainSpeedKmh);cmd.AddValue("trainStartX","Initial train coordinate m",trainStartX);
    cmd.AddValue("enbDistance","eNB spacing m",enbDistance);cmd.AddValue("conflictPointX","Scenario crossing coordinate m, not object range",conflictPointX);
    cmd.AddValue("decel","Assumed braking magnitude m/s^2",decel);cmd.AddValue("reactionSec","Assumed reaction time s",reactionSec);
    cmd.AddValue("safetyMarginM","Scenario stopping margin m",safetyMarginM);cmd.AddValue("readerSec","Reserved reader time s",readerSec);
    cmd.AddValue("pacingMs","Application fragment spacing ms",pacingMs);cmd.AddValue("telemetryMs","Telemetry interval ms",telemetryMs);
    cmd.AddValue("windowMs","Rolling DL evidence goodput window ms",windowMs);cmd.AddValue("wireDelayMs","Remote-host/PGW fixed wire delay",wireDelayMs);
    cmd.AddValue("rngSeed","Seed",seed);cmd.AddValue("rngRun","Run number",runNumber);cmd.AddValue("datagramBytes","UDP bytes including 16-byte application header",datagram);
    cmd.AddValue("bandwidthRb","LTE RB bandwidth",bandwidthRb);cmd.AddValue("backgroundEnabled","Enable DL competing load",backgroundEnabled);
    cmd.AddValue("backgroundRate","Offered competing DL UDP load",backgroundRate);cmd.Parse(argc,argv);
    for(double x:{simTime,triggerMs,trainSpeedKmh,trainStartX,enbDistance,conflictPointX,decel,reactionSec,safetyMarginM,readerSec,pacingMs,telemetryMs,windowMs,wireDelayMs})
        if(!std::isfinite(x))throw std::runtime_error("nonfinite scenario argument");
    if(scheduleCsv.empty()||outputPrefix.empty()||outputPrefix.back()!='/'||triggerMs<1000||triggerMs>=simTime*1000||pacingMs<=0||telemetryMs<=0||windowMs<=0||wireDelayMs<0||!seed||!runNumber||enbDistance<=0)
        throw std::runtime_error("invalid experiment arguments");
    e4dl::ComputeDeadline(triggerMs,conflictPointX-trainStartX-trainSpeedKmh/3.6*triggerMs/1000,trainSpeedKmh/3.6,decel,reactionSec,safetyMarginM,readerSec);
    e4dl::FragmentCount(1,datagram);e4dl::Selected("E0",e4Mode);
    RngSeedManager::SetSeed(seed);RngSeedManager::SetRun(runNumber);
    run=std::make_unique<Experiment>();run->mode=e4Mode;run->prefix=outputPrefix;run->triggerMs=triggerMs;run->stopSec=simTime;
    run->pacingMs=pacingMs;run->telemetryMs=telemetryMs;run->windowMs=windowMs;run->datagram=datagram;
    for(const auto& row:e4dl::Load(scheduleCsv,triggerMs)){State s;s.row=row;run->states.push_back(s);}
    auto epc=CreateObject<PointToPointEpcHelper>();auto lte=CreateObject<LteHelper>();lte->SetEpcHelper(epc);
    lte->SetSchedulerType("ns3::PfFfMacScheduler");lte->SetHandoverAlgorithmType("ns3::A3RsrpHandoverAlgorithm");
    lte->SetHandoverAlgorithmAttribute("Hysteresis",DoubleValue(3.));lte->SetHandoverAlgorithmAttribute("TimeToTrigger",TimeValue(MilliSeconds(256)));
    lte->SetAttribute("PathlossModel",StringValue("ns3::FriisPropagationLossModel"));
    lte->SetEnbDeviceAttribute("DlEarfcn",UintegerValue(9410));lte->SetEnbDeviceAttribute("UlEarfcn",UintegerValue(27410));
    lte->SetEnbDeviceAttribute("DlBandwidth",UintegerValue(bandwidthRb));lte->SetEnbDeviceAttribute("UlBandwidth",UintegerValue(bandwidthRb));
    Config::SetDefault("ns3::LteEnbPhy::TxPower",DoubleValue(46.));Config::SetDefault("ns3::LteUePhy::TxPower",DoubleValue(23.));
    NodeContainer enbs,ues,servers;enbs.Create(2);ues.Create(1);servers.Create(1);
    auto positions=CreateObject<ListPositionAllocator>();positions->Add(Vector(0,0,30));positions->Add(Vector(enbDistance,0,30));
    MobilityHelper em;em.SetPositionAllocator(positions);em.SetMobilityModel("ns3::ConstantPositionMobilityModel");em.Install(enbs);
    MobilityHelper um;um.SetMobilityModel("ns3::ConstantVelocityMobilityModel");um.Install(ues);
    auto motion=ues.Get(0)->GetObject<ConstantVelocityMobilityModel>();motion->SetPosition(Vector(trainStartX,50,1.5));motion->SetVelocity(Vector(trainSpeedKmh/3.6,0,0));
    auto enbDevs=lte->InstallEnbDevice(enbs);auto ueDevs=lte->InstallUeDevice(ues);lte->AddX2Interface(enbs);
    InternetStackHelper internet;internet.Install(servers);internet.Install(ues);
    PointToPointHelper wire;wire.SetDeviceAttribute("DataRate",DataRateValue(DataRate("100Gbps")));wire.SetDeviceAttribute("Mtu",UintegerValue(1500));wire.SetChannelAttribute("Delay",TimeValue(Seconds(wireDelayMs/1000)));
    auto wireDevices=wire.Install(epc->GetPgwNode(),servers.Get(0));Ipv4AddressHelper addresses;addresses.SetBase("1.0.0.0","255.0.0.0");addresses.Assign(wireDevices);
    Ipv4StaticRoutingHelper routing;routing.GetStaticRouting(servers.Get(0)->GetObject<Ipv4>())->AddNetworkRouteTo(Ipv4Address("7.0.0.0"),Ipv4Mask("255.0.0.0"),1);
    auto ueAddresses=epc->AssignUeIpv4Address(ueDevs);routing.GetStaticRouting(ues.Get(0)->GetObject<Ipv4>())->SetDefaultRoute(epc->GetUeDefaultGatewayAddress(),1);
    lte->Attach(ueDevs.Get(0),enbDevs.Get(0));
    if(backgroundEnabled){
        PacketSinkHelper sink("ns3::UdpSocketFactory",InetSocketAddress(Ipv4Address::GetAny(),5000));auto apps=sink.Install(ues.Get(0));apps.Start(Seconds(.1));apps.Stop(Seconds(simTime));
        OnOffHelper traffic("ns3::UdpSocketFactory",InetSocketAddress(ueAddresses.GetAddress(0),5000));traffic.SetAttribute("DataRate",DataRateValue(DataRate(backgroundRate)));
        traffic.SetAttribute("PacketSize",UintegerValue(1200));traffic.SetAttribute("OnTime",StringValue("ns3::ConstantRandomVariable[Constant=1]"));traffic.SetAttribute("OffTime",StringValue("ns3::ConstantRandomVariable[Constant=0]"));
        auto apps2=traffic.Install(servers.Get(0));apps2.Start(Seconds(.5));apps2.Stop(Seconds(simTime-.1));
    }
    // Resolve from actual ns-3 mobility state before any ready-time event at the same timestamp.
    run->train=ues.Get(0);Simulator::Schedule(Seconds(triggerMs/1000),&Experiment::Resolve,run.get(),conflictPointX,decel,reactionSec,safetyMarginM,readerSec);
    run->Install(servers.Get(0),ues.Get(0),ueAddresses.GetAddress(0));
    Config::Connect("/NodeList/*/DeviceList/*/ComponentCarrierMapUe/*/LteUePhy/ReportCurrentCellRsrpSinr",MakeCallback(&Radio));
    Config::Connect("/NodeList/*/DeviceList/*/LteUeRrc/HandoverStart",MakeCallback(&HoStart));
    Config::Connect("/NodeList/*/DeviceList/*/LteUeRrc/HandoverEndOk",MakeCallback(&HoEnd));
    Simulator::Stop(Seconds(simTime));Simulator::Run();run->Finish();Simulator::Destroy();run.reset();return 0;
}
