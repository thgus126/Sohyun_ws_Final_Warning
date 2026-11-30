/*
 * lte_railway_v1.cc
 *
 * ns-3.47 baseline railway LTE/EPC scenario
 *
 * Topology:
 *   RemoteHost -- EPC/PGW -- eNB0 ===== moving Train UE ===== eNB1
 *
 * Features:
 *   - 2 eNBs, 1 moving UE
 *   - 10 MHz LTE bandwidth (50 RB)
 *   - 700 MHz-class FDD settings using Band-28-style EARFCN
 *       DL EARFCN 9410  ~= 778 MHz
 *       UL EARFCN 27410 ~= 723 MHz
 *   - A3-RSRP automatic X2 handover
 *   - Downlink UDP traffic
 *   - CSV logs:
 *       railway_radio.csv       : RSRP/SINR PHY trace
 *       railway_throughput.csv  : 1 s application throughput + train position
 *       railway_handover.csv    : handover start/end events
 *       railway_flow_summary.csv: FlowMonitor summary
 *
 * IMPORTANT:
 *   This is an LTE-R-parameterized LTE/EPC baseline, not a validated reproduction
 *   of an operational LTE-R network. Calibrate propagation, eNB layout, antenna,
 *   load, scheduler, and mobility with measured LTE-R data before making
 *   operational claims.
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/lte-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include "edge_trace_replay_v4.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("LteRailwayEdgeV4");

// -----------------------------------------------------------------------------
// Global log state
// -----------------------------------------------------------------------------

static std::ofstream g_radioCsv;
static std::ofstream g_throughputCsv;
static std::ofstream g_handoverCsv;

static Ptr<Node> g_trainNode;
static uint64_t g_intervalRxBytes = 0;
static uint64_t g_totalRxBytes = 0;
static double g_samplePeriodSec = 1.0;

// Latest serving cell observed in PHY trace
static uint16_t g_lastCellId = 0;
static std::unique_ptr<edgecomm::ReplayHarnessV4> g_edgeReplayV4;

// -----------------------------------------------------------------------------
// Application throughput callbacks
// -----------------------------------------------------------------------------

static void
RxPacketTrace(Ptr<const Packet> packet, const Address&)
{
    g_intervalRxBytes += packet->GetSize();
    g_totalRxBytes += packet->GetSize();
}

static void
SampleThroughput()
{
    const double now = Simulator::Now().GetSeconds();

    Vector pos(0.0, 0.0, 0.0);
    Vector vel(0.0, 0.0, 0.0);

    Ptr<MobilityModel> mobility = g_trainNode->GetObject<MobilityModel>();
    if (mobility)
    {
        pos = mobility->GetPosition();
        vel = mobility->GetVelocity();
    }

    const double throughputMbps =
        (static_cast<double>(g_intervalRxBytes) * 8.0) /
        (g_samplePeriodSec * 1e6);

    g_throughputCsv << std::fixed << std::setprecision(6)
                    << now << ","
                    << pos.x << ","
                    << pos.y << ","
                    << pos.z << ","
                    << vel.x << ","
                    << g_lastCellId << ","
                    << g_intervalRxBytes << ","
                    << throughputMbps << "\n";

    g_throughputCsv.flush();
    g_intervalRxBytes = 0;

    Simulator::Schedule(Seconds(g_samplePeriodSec), &SampleThroughput);
}

// -----------------------------------------------------------------------------
// PHY RSRP/SINR trace
// ns-3.47 LteUePhy::ReportCurrentCellRsrpSinr callback:
//   cellId, rnti, rsrp, sinr, componentCarrierId
//
// The SINR value is linear in this PHY trace, so we also store 10*log10(SINR).
// -----------------------------------------------------------------------------

static void
ReportCurrentCellRsrpSinr(std::string context,
                          uint16_t cellId,
                          uint16_t rnti,
                          double rsrp,
                          double sinrLinear,
                          uint8_t componentCarrierId)
{
    g_lastCellId = cellId;

    double sinrDb = -std::numeric_limits<double>::infinity();
    if (sinrLinear > 0.0)
    {
        sinrDb = 10.0 * std::log10(sinrLinear);
    }

    if (g_edgeReplayV4)
    {
        g_edgeReplayV4->UpdateRadio(cellId, rsrp, sinrDb);
    }

    Vector pos(0.0, 0.0, 0.0);
    if (g_trainNode)
    {
        Ptr<MobilityModel> mobility = g_trainNode->GetObject<MobilityModel>();
        if (mobility)
        {
            pos = mobility->GetPosition();
        }
    }

    g_radioCsv << std::fixed << std::setprecision(9)
               << Simulator::Now().GetSeconds() << ","
               << cellId << ","
               << rnti << ","
               << static_cast<uint32_t>(componentCarrierId) << ","
               << pos.x << ","
               << pos.y << ","
               << rsrp << ","
               << sinrLinear << ","
               << sinrDb << "\n";

    g_radioCsv.flush();
}

// -----------------------------------------------------------------------------
// Handover trace callbacks (UE RRC)
// -----------------------------------------------------------------------------

static void
NotifyHandoverStartUe(std::string context,
                      uint64_t imsi,
                      uint16_t cellId,
                      uint16_t rnti,
                      uint16_t targetCellId)
{
    if (g_edgeReplayV4)
    {
        g_edgeReplayV4->SetHandoverActive(true);
    }
    g_handoverCsv << std::fixed << std::setprecision(6)
                  << Simulator::Now().GetSeconds()
                  << ",START,"
                  << imsi << ","
                  << rnti << ","
                  << cellId << ","
                  << targetCellId << "\n";
    g_handoverCsv.flush();

    std::cout << Simulator::Now().GetSeconds()
              << " s: UE handover START, IMSI=" << imsi
              << ", sourceCell=" << cellId
              << ", targetCell=" << targetCellId
              << std::endl;
}

static void
NotifyHandoverEndOkUe(std::string context,
                      uint64_t imsi,
                      uint16_t cellId,
                      uint16_t rnti)
{
    if (g_edgeReplayV4)
    {
        g_edgeReplayV4->SetHandoverActive(false);
    }
    g_handoverCsv << std::fixed << std::setprecision(6)
                  << Simulator::Now().GetSeconds()
                  << ",END_OK,"
                  << imsi << ","
                  << rnti << ","
                  << cellId << ","
                  << cellId << "\n";
    g_handoverCsv.flush();

    std::cout << Simulator::Now().GetSeconds()
              << " s: UE handover END_OK, IMSI=" << imsi
              << ", newCell=" << cellId
              << std::endl;
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------

int
main(int argc, char* argv[])
{
    // -------------------------
    // User-adjustable parameters
    // -------------------------
    double simTime = 70.0;             // seconds
    double trainSpeedKmh = 100.0;      // km/h
    double enbDistance = 1200.0;       // meters
    double trainStartX = -300.0;       // meters
    double trainY = 50.0;              // meters offset from track-side eNB line
    double enbHeight = 30.0;           // meters
    double ueHeight = 1.5;             // meters
    double enbTxPowerDbm = 46.0;       // baseline only
    std::string appRate = "20Mbps";    // offered downlink UDP load
    uint32_t packetSize = 1200;         // bytes
    double samplePeriod = 1.0;          // seconds
    std::string scheduleCsv = "";       // optional edge_comm schedule
    std::string networkResultCsv = "network_result.csv";
    std::string uplinkTelemetryCsv = "edge_uplink_telemetry.csv";
    double telemetrySampleMs = 100.0;
    double rollingGoodputWindowMs = 1000.0;
    double traceTimeOffsetSec = 1.0;    // LTE attach warm-up
    uint16_t uplinkPort = 6000;
    uint64_t rngSeed = 12345;
    uint64_t rngRun = 1;
    double offeredLoadFactor = 1.0;
    double pacingOverrideMs = 0.0;
    bool strictCorePriority = false;
    double detailDelayMs = 0.0;
    std::string auxOutputPrefix = "";

    // 10 MHz LTE = 50 RB
    uint16_t dlBandwidthRb = 50;
    uint16_t ulBandwidthRb = 50;

    // 700 MHz-class FDD baseline (Band-28-style mapping)
    uint32_t dlEarfcn = 9410;            // ~778 MHz
    uint32_t ulEarfcn = 27410;           // ~723 MHz

    CommandLine cmd(__FILE__);
    cmd.AddValue("simTime", "Simulation time [s]", simTime);
    cmd.AddValue("trainSpeedKmh", "Train speed [km/h]", trainSpeedKmh);
    cmd.AddValue("enbDistance", "Distance between the two eNBs [m]", enbDistance);
    cmd.AddValue("trainStartX", "Initial train x-coordinate [m]", trainStartX);
    cmd.AddValue("trainY", "Train y-coordinate [m]", trainY);
    cmd.AddValue("enbTxPowerDbm", "eNB TX power [dBm]", enbTxPowerDbm);
    cmd.AddValue("appRate", "Offered DL UDP data rate", appRate);
    cmd.AddValue("packetSize", "UDP payload size [bytes]", packetSize);
    cmd.AddValue("samplePeriod", "Throughput sampling period [s]", samplePeriod);
    cmd.AddValue("scheduleCsv", "edge_comm v1 uplink schedule CSV", scheduleCsv);
    cmd.AddValue("networkResultCsv", "Per-message result CSV", networkResultCsv);
    cmd.AddValue("uplinkTelemetryCsv", "Rolling uplink telemetry CSV", uplinkTelemetryCsv);
    cmd.AddValue("telemetrySampleMs", "Uplink telemetry sample interval [ms]", telemetrySampleMs);
    cmd.AddValue("rollingGoodputWindowMs", "Rolling uplink goodput window [ms]", rollingGoodputWindowMs);
    cmd.AddValue("traceTimeOffsetSec", "Schedule zero offset after LTE warm-up [s]", traceTimeOffsetSec);
    cmd.AddValue("uplinkPort", "Remote-host UDP uplink port", uplinkPort);
    cmd.AddValue("rngSeed", "ns-3 RNG seed (fixed across comparable runs)", rngSeed);
    cmd.AddValue("rngRun", "ns-3 independent RNG run number", rngRun);
    cmd.AddValue("offeredLoadFactor", "Compress P1 inter-arrival times by this factor", offeredLoadFactor);
    cmd.AddValue("pacingOverrideMs", "Fragment pacing override; zero uses schedule value", pacingOverrideMs);
    cmd.AddValue("strictCorePriority", "Serve queued CORE fragments before regular fragments", strictCorePriority);
    cmd.AddValue("detailDelayMs", "Additional DETAIL enqueue delay [ms]", detailDelayMs);
    cmd.AddValue("auxOutputPrefix", "Prefix for railway auxiliary CSV paths", auxOutputPrefix);
    cmd.Parse(argc, argv);

    if (rngSeed == 0 || rngRun == 0 || offeredLoadFactor <= 0.0 ||
        pacingOverrideMs < 0.0 || detailDelayMs < 0.0)
    {
        throw std::runtime_error("invalid v4 RNG/load/pacing/detail-delay argument");
    }
    g_samplePeriodSec = samplePeriod;

    const double trainSpeedMs = trainSpeedKmh / 3.6;

    // Reproducibility
    RngSeedManager::SetSeed(rngSeed);
    RngSeedManager::SetRun(rngRun);

    // -------------------------
    // LTE/EPC helpers
    // -------------------------
    Ptr<PointToPointEpcHelper> epcHelper = CreateObject<PointToPointEpcHelper>();
    Ptr<LteHelper> lteHelper = CreateObject<LteHelper>();
    lteHelper->SetEpcHelper(epcHelper);

    // Scheduler and handover algorithm
    lteHelper->SetSchedulerType("ns3::PfFfMacScheduler");
    lteHelper->SetHandoverAlgorithmType("ns3::A3RsrpHandoverAlgorithm");
    lteHelper->SetHandoverAlgorithmAttribute("Hysteresis", DoubleValue(3.0));
    lteHelper->SetHandoverAlgorithmAttribute("TimeToTrigger",
                                             TimeValue(MilliSeconds(256)));

    // Simple first-version propagation baseline.
    // Replace/calibrate with a railway-specific model or measured trace later.
    lteHelper->SetAttribute("PathlossModel",
                            StringValue("ns3::FriisPropagationLossModel"));

    // LTE carrier / bandwidth settings
    lteHelper->SetEnbDeviceAttribute("DlEarfcn", UintegerValue(dlEarfcn));
    lteHelper->SetEnbDeviceAttribute("UlEarfcn", UintegerValue(ulEarfcn));
    lteHelper->SetEnbDeviceAttribute("DlBandwidth",
                                     UintegerValue(dlBandwidthRb));
    lteHelper->SetEnbDeviceAttribute("UlBandwidth",
                                     UintegerValue(ulBandwidthRb));

    // PHY power
    Config::SetDefault("ns3::LteEnbPhy::TxPower",
                       DoubleValue(enbTxPowerDbm));

    // -------------------------
    // Nodes
    // -------------------------
    NodeContainer enbNodes;
    enbNodes.Create(2);

    NodeContainer ueNodes;
    ueNodes.Create(1);
    g_trainNode = ueNodes.Get(0);

    // -------------------------
    // eNB mobility
    // -------------------------
    Ptr<ListPositionAllocator> enbPositions = CreateObject<ListPositionAllocator>();
    enbPositions->Add(Vector(0.0, 0.0, enbHeight));
    enbPositions->Add(Vector(enbDistance, 0.0, enbHeight));

    MobilityHelper enbMobility;
    enbMobility.SetPositionAllocator(enbPositions);
    enbMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    enbMobility.Install(enbNodes);

    // -------------------------
    // Train mobility
    // -------------------------
    MobilityHelper ueMobility;
    ueMobility.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    ueMobility.Install(ueNodes);

    Ptr<ConstantVelocityMobilityModel> trainMobility =
        ueNodes.Get(0)->GetObject<ConstantVelocityMobilityModel>();

    trainMobility->SetPosition(Vector(trainStartX, trainY, ueHeight));
    trainMobility->SetVelocity(Vector(trainSpeedMs, 0.0, 0.0));

    // -------------------------
    // LTE devices
    // -------------------------
    NetDeviceContainer enbLteDevs = lteHelper->InstallEnbDevice(enbNodes);
    NetDeviceContainer ueLteDevs = lteHelper->InstallUeDevice(ueNodes);

    // X2 is required for X2 handover between the two eNBs
    lteHelper->AddX2Interface(enbNodes);

    // -------------------------
    // EPC + remote host
    // -------------------------
    Ptr<Node> pgw = epcHelper->GetPgwNode();

    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);
    Ptr<Node> remoteHost = remoteHostContainer.Get(0);

    InternetStackHelper internet;
    internet.Install(remoteHostContainer);
    internet.Install(ueNodes);

    PointToPointHelper p2ph;
    p2ph.SetDeviceAttribute("DataRate", DataRateValue(DataRate("100Gbps")));
    p2ph.SetDeviceAttribute("Mtu", UintegerValue(1500));
    p2ph.SetChannelAttribute("Delay", TimeValue(MilliSeconds(5)));

    NetDeviceContainer internetDevices = p2ph.Install(pgw, remoteHost);

    Ipv4AddressHelper ipv4h;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");
    Ipv4InterfaceContainer internetIpIfaces =
        ipv4h.Assign(internetDevices);

    Ipv4Address remoteHostAddr = internetIpIfaces.GetAddress(1);

    // Route from remote host to LTE UE subnet
    Ipv4StaticRoutingHelper ipv4RoutingHelper;
    Ptr<Ipv4StaticRouting> remoteHostStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(remoteHost->GetObject<Ipv4>());

    remoteHostStaticRouting->AddNetworkRouteTo(
        Ipv4Address("7.0.0.0"),
        Ipv4Mask("255.0.0.0"),
        1);

    // UE IPv4 address
    Ipv4InterfaceContainer ueIpIfaces =
        epcHelper->AssignUeIpv4Address(NetDeviceContainer(ueLteDevs));

    Ptr<Ipv4StaticRouting> ueStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(ueNodes.Get(0)->GetObject<Ipv4>());

    ueStaticRouting->SetDefaultRoute(
        epcHelper->GetUeDefaultGatewayAddress(),
        1);

    // Initially attach to eNB #0.
    // A3-RSRP + X2 should later hand over to eNB #1 as the train moves.
    lteHelper->Attach(ueLteDevs.Get(0), enbLteDevs.Get(0));

    // -------------------------
    // UDP application
    // -------------------------
    const uint16_t dlPort = 5000;

    PacketSinkHelper sinkHelper(
        "ns3::UdpSocketFactory",
        InetSocketAddress(Ipv4Address::GetAny(), dlPort));

    ApplicationContainer sinkApps = sinkHelper.Install(ueNodes.Get(0));
    sinkApps.Start(Seconds(0.1));
    sinkApps.Stop(Seconds(simTime));

    Ptr<PacketSink> sink = DynamicCast<PacketSink>(sinkApps.Get(0));
    sink->TraceConnectWithoutContext("Rx", MakeCallback(&RxPacketTrace));

    OnOffHelper dlClient(
        "ns3::UdpSocketFactory",
        InetSocketAddress(ueIpIfaces.GetAddress(0), dlPort));

    dlClient.SetAttribute("DataRate", DataRateValue(DataRate(appRate)));
    dlClient.SetAttribute("PacketSize", UintegerValue(packetSize));
    dlClient.SetAttribute("OnTime",
                          StringValue("ns3::ConstantRandomVariable[Constant=1]"));
    dlClient.SetAttribute("OffTime",
                          StringValue("ns3::ConstantRandomVariable[Constant=0]"));

    ApplicationContainer clientApps = dlClient.Install(remoteHost);
    clientApps.Start(Seconds(0.5));
    clientApps.Stop(Seconds(simTime - 0.1));

    // Optional edge_comm schedule replay. Existing downlink remains unchanged.
    if (!scheduleCsv.empty())
    {
        auto schedule = edgecomm::LoadScheduleCsvV4(scheduleCsv);
        g_edgeReplayV4 = std::make_unique<edgecomm::ReplayHarnessV4>(
            std::move(schedule), networkResultCsv, uplinkTelemetryCsv, traceTimeOffsetSec,
            telemetrySampleMs, rollingGoodputWindowMs, offeredLoadFactor,
            pacingOverrideMs, strictCorePriority, detailDelayMs);
        g_edgeReplayV4->Install(ueNodes.Get(0),
                              remoteHost,
                              remoteHostAddr,
                              uplinkPort,
                              packetSize,
                              simTime);
    }

    // -------------------------
    // CSV logs
    // -------------------------
    g_radioCsv.open(auxOutputPrefix + "railway_radio.csv", std::ios::out);
    g_throughputCsv.open(auxOutputPrefix + "railway_throughput.csv", std::ios::out);
    g_handoverCsv.open(auxOutputPrefix + "railway_handover.csv", std::ios::out);

    if (!g_radioCsv.is_open() ||
        !g_throughputCsv.is_open() ||
        !g_handoverCsv.is_open())
    {
        NS_FATAL_ERROR("Could not open one or more CSV output files.");
    }

    g_radioCsv
        << "time_s,cell_id,rnti,cc_id,train_x_m,train_y_m,"
        << "rsrp_trace_value,sinr_linear,sinr_db\n";

    g_throughputCsv
        << "time_s,train_x_m,train_y_m,train_z_m,train_vx_mps,"
        << "serving_cell_id,rx_bytes_interval,throughput_mbps\n";

    g_handoverCsv
        << "time_s,event,imsi,rnti,source_or_current_cell,target_or_current_cell\n";

    // -------------------------
    // Trace connections
    // -------------------------
    Config::Connect(
        "/NodeList/*/DeviceList/*/ComponentCarrierMapUe/*/"
        "LteUePhy/ReportCurrentCellRsrpSinr",
        MakeCallback(&ReportCurrentCellRsrpSinr));

    Config::Connect(
        "/NodeList/*/DeviceList/*/LteUeRrc/HandoverStart",
        MakeCallback(&NotifyHandoverStartUe));

    Config::Connect(
        "/NodeList/*/DeviceList/*/LteUeRrc/HandoverEndOk",
        MakeCallback(&NotifyHandoverEndOkUe));

    // Built-in LTE traces are also useful for debugging/validation
    lteHelper->EnablePhyTraces();
    lteHelper->EnableMacTraces();
    lteHelper->EnableRlcTraces();
    lteHelper->EnablePdcpTraces();

    // -------------------------
    // FlowMonitor
    // -------------------------
    FlowMonitorHelper flowmonHelper;
    Ptr<FlowMonitor> flowMonitor = flowmonHelper.InstallAll();

    // Start throughput sampling after traffic begins
    Simulator::Schedule(Seconds(samplePeriod), &SampleThroughput);

    std::cout << "=== LTE Railway Edge v4 ===" << std::endl;
    std::cout << "Train speed      : " << trainSpeedKmh
              << " km/h (" << trainSpeedMs << " m/s)" << std::endl;
    std::cout << "eNB distance     : " << enbDistance << " m" << std::endl;
    std::cout << "DL EARFCN        : " << dlEarfcn << std::endl;
    std::cout << "UL EARFCN        : " << ulEarfcn << std::endl;
    std::cout << "Bandwidth        : 50 RB ~= 10 MHz" << std::endl;
    std::cout << "Offered DL load  : " << appRate << std::endl;
    std::cout << "RNG seed/run     : " << rngSeed << "/" << rngRun << std::endl;
    std::cout << "P1 load factor   : " << offeredLoadFactor << std::endl;
    std::cout << "Pacing override  : " << pacingOverrideMs << " ms" << std::endl;
    std::cout << "Strict CORE prio : " << strictCorePriority << std::endl;
    std::cout << "DETAIL delay     : " << detailDelayMs << " ms" << std::endl;
    std::cout << "UE IP            : " << ueIpIfaces.GetAddress(0) << std::endl;
    std::cout << "Remote host IP   : " << remoteHostAddr << std::endl;

    // -------------------------
    // Run
    // -------------------------
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    if (g_edgeReplayV4)
    {
        g_edgeReplayV4->WriteResults();
    }

    // -------------------------
    // FlowMonitor CSV summary
    // -------------------------
    flowMonitor->CheckForLostPackets();

    std::ofstream flowCsv(auxOutputPrefix + "railway_flow_summary.csv", std::ios::out);
    flowCsv
        << "flow_id,src_ip,src_port,dst_ip,dst_port,protocol,"
        << "tx_packets,rx_packets,lost_packets,tx_bytes,rx_bytes,"
        << "mean_delay_ms,throughput_mbps\n";

    Ptr<Ipv4FlowClassifier> classifier =
        DynamicCast<Ipv4FlowClassifier>(flowmonHelper.GetClassifier());

    const auto stats = flowMonitor->GetFlowStats();

    for (const auto& kv : stats)
    {
        const FlowId flowId = kv.first;
        const FlowMonitor::FlowStats& st = kv.second;
        Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow(flowId);

        double meanDelayMs = 0.0;
        if (st.rxPackets > 0)
        {
            meanDelayMs =
                st.delaySum.GetSeconds() * 1000.0 /
                static_cast<double>(st.rxPackets);
        }

        double throughputMbps = 0.0;
        if (st.rxPackets > 0 &&
            st.timeLastRxPacket > st.timeFirstTxPacket)
        {
            const double duration =
                (st.timeLastRxPacket - st.timeFirstTxPacket).GetSeconds();

            throughputMbps =
                (static_cast<double>(st.rxBytes) * 8.0) /
                (duration * 1e6);
        }

        flowCsv << flowId << ","
                << t.sourceAddress << ","
                << t.sourcePort << ","
                << t.destinationAddress << ","
                << t.destinationPort << ","
                << static_cast<uint32_t>(t.protocol) << ","
                << st.txPackets << ","
                << st.rxPackets << ","
                << st.lostPackets << ","
                << st.txBytes << ","
                << st.rxBytes << ","
                << meanDelayMs << ","
                << throughputMbps << "\n";
    }

    flowCsv.close();

    std::cout << "Total received application bytes: "
              << g_totalRxBytes << std::endl;

    std::cout << "CSV outputs:" << std::endl;
    std::cout << "  " << auxOutputPrefix << "railway_radio.csv" << std::endl;
    std::cout << "  " << auxOutputPrefix << "railway_throughput.csv" << std::endl;
    std::cout << "  " << auxOutputPrefix << "railway_handover.csv" << std::endl;
    std::cout << "  " << auxOutputPrefix << "railway_flow_summary.csv" << std::endl;
    if (g_edgeReplayV4)
    {
        std::cout << "  " << networkResultCsv << std::endl;
        std::cout << "  " << uplinkTelemetryCsv << std::endl;
    }

    g_radioCsv.close();
    g_throughputCsv.close();
    g_handoverCsv.close();

    Simulator::Destroy();
    return 0;
}
