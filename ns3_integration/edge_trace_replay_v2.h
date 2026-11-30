#ifndef EDGE_TRACE_REPLAY_V2_H
#define EDGE_TRACE_REPLAY_V2_H

#include "ns3/application.h"
#include "ns3/header.h"
#include "ns3/inet-socket-address.h"
#include "ns3/ipv4-address.h"
#include "ns3/node.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include "ns3/socket.h"
#include "ns3/udp-socket-factory.h"
#include "ns3/uinteger.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ns3
{
namespace edgecomm
{

struct ScheduleRow
{
    std::string messageId;
    std::string sourceMessageId;
    std::string correlationId;
    std::string sceneId;
    std::string frameId;
    double txMs{0.0};
    std::string payloadType;
    std::string quality;
    uint64_t payloadBytes{0};
    double deadlineMs{0.0};
    double ttlMs{0.0};
    std::string direction;
    std::string destination;
    std::string executionTarget;
};

inline std::vector<std::string>
SplitCsvLine(const std::string& line)
{
    std::vector<std::string> values;
    std::stringstream stream(line);
    std::string value;
    while (std::getline(stream, value, ','))
    {
        values.push_back(value);
    }
    if (!line.empty() && line.back() == ',')
    {
        values.emplace_back();
    }
    return values;
}

inline std::vector<ScheduleRow>
LoadScheduleCsv(const std::string& path)
{
    std::ifstream input(path);
    if (!input.is_open())
    {
        throw std::runtime_error("could not open schedule CSV: " + path);
    }
    const std::vector<std::string> expected = {
        "message_id", "source_message_id", "correlation_id", "scene_id", "frame_id", "t_tx_ms",
        "payload_type", "quality", "payload_size_bytes", "deadline_ms", "ttl_ms", "direction",
        "destination", "execution_target"};
    std::string line;
    if (!std::getline(input, line) || SplitCsvLine(line) != expected)
    {
        throw std::runtime_error("schedule CSV header does not match edge_comm.v1 contract");
    }
    std::vector<ScheduleRow> rows;
    std::unordered_set<std::string> messageIds;
    uint32_t lineNumber = 1;
    while (std::getline(input, line))
    {
        ++lineNumber;
        if (line.empty())
        {
            continue;
        }
        const auto values = SplitCsvLine(line);
        if (values.size() != expected.size())
        {
            throw std::runtime_error("invalid schedule CSV column count at line " +
                                     std::to_string(lineNumber));
        }
        ScheduleRow row;
        row.messageId = values[0];
        row.sourceMessageId = values[1];
        row.correlationId = values[2];
        row.sceneId = values[3];
        row.frameId = values[4];
        row.txMs = std::stod(values[5]);
        row.payloadType = values[6];
        row.quality = values[7];
        row.payloadBytes = std::stoull(values[8]);
        row.deadlineMs = std::stod(values[9]);
        row.ttlMs = std::stod(values[10]);
        row.direction = values[11];
        row.destination = values[12];
        row.executionTarget = values[13];
        if (row.messageId.empty() || !messageIds.insert(row.messageId).second)
        {
            throw std::runtime_error("empty or duplicate schedule message_id at line " +
                                     std::to_string(lineNumber));
        }
        if (row.direction != "UPLINK")
        {
            throw std::runtime_error("edge replay only accepts UPLINK rows");
        }
        if (row.txMs < 0.0 || row.payloadBytes == 0 || row.deadlineMs <= 0.0 ||
            row.ttlMs < row.deadlineMs)
        {
            throw std::runtime_error("invalid time/size fields at schedule line " +
                                     std::to_string(lineNumber));
        }
        rows.push_back(row);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const ScheduleRow& left, const ScheduleRow& right) {
        return left.txMs < right.txMs;
    });
    return rows;
}

class EdgeFragmentHeader : public Header
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::edgecomm::EdgeFragmentHeader")
                                .SetParent<Header>()
                                .AddConstructor<EdgeFragmentHeader>();
        return tid;
    }

    TypeId GetInstanceTypeId() const override
    {
        return GetTypeId();
    }

    uint32_t GetSerializedSize() const override
    {
        return 16;
    }

    void Serialize(Buffer::Iterator start) const override
    {
        start.WriteHtonU32(kMagic);
        start.WriteHtonU32(m_messageIndex);
        start.WriteHtonU32(m_fragmentIndex);
        start.WriteHtonU32(m_fragmentCount);
    }

    uint32_t Deserialize(Buffer::Iterator start) override
    {
        const uint32_t magic = start.ReadNtohU32();
        if (magic != kMagic)
        {
            m_valid = false;
            return 16;
        }
        m_messageIndex = start.ReadNtohU32();
        m_fragmentIndex = start.ReadNtohU32();
        m_fragmentCount = start.ReadNtohU32();
        m_valid = true;
        return 16;
    }

    void Print(std::ostream& os) const override
    {
        os << "message=" << m_messageIndex << " fragment=" << m_fragmentIndex << "/"
           << m_fragmentCount;
    }

    void Set(uint32_t messageIndex, uint32_t fragmentIndex, uint32_t fragmentCount)
    {
        m_messageIndex = messageIndex;
        m_fragmentIndex = fragmentIndex;
        m_fragmentCount = fragmentCount;
        m_valid = true;
    }

    bool IsValid() const { return m_valid; }
    uint32_t GetMessageIndex() const { return m_messageIndex; }
    uint32_t GetFragmentIndex() const { return m_fragmentIndex; }
    uint32_t GetFragmentCount() const { return m_fragmentCount; }

  private:
    static constexpr uint32_t kMagic = 0x45444745; // EDGE
    uint32_t m_messageIndex{0};
    uint32_t m_fragmentIndex{0};
    uint32_t m_fragmentCount{0};
    bool m_valid{false};
};

struct MessageState
{
    ScheduleRow row;
    bool sendAttempted{false};
    double actualTxMs{std::numeric_limits<double>::quiet_NaN()};
    double completionRxMs{std::numeric_limits<double>::quiet_NaN()};
    uint32_t expectedFragments{0};
    uint32_t packetsTx{0};
    uint32_t packetsRx{0};
    uint64_t txPayloadBytes{0};
    uint64_t rxPayloadBytes{0};
    double receivedDelaySumMs{0.0};
    std::set<uint32_t> receivedFragments;
    uint16_t servingCell{0};
    double rsrpTraceValue{std::numeric_limits<double>::quiet_NaN()};
    double sinrDb{std::numeric_limits<double>::quiet_NaN()};
    bool handoverActive{false};
};

class ReplayHarness;

class UplinkReceiver : public Application
{
  public:
    void Configure(uint16_t port, ReplayHarness* harness)
    {
        m_port = port;
        m_harness = harness;
    }

  private:
    void StartApplication() override;
    void StopApplication() override;
    void HandleRead(Ptr<Socket> socket);

    Ptr<Socket> m_socket;
    uint16_t m_port{0};
    ReplayHarness* m_harness{nullptr};
};

class UplinkSender : public Application
{
  public:
    void Configure(Ipv4Address peer,
                   uint16_t port,
                   uint32_t datagramBytes,
                   double traceOffsetSec,
                   ReplayHarness* harness)
    {
        m_peer = peer;
        m_port = port;
        m_datagramBytes = datagramBytes;
        m_traceOffsetSec = traceOffsetSec;
        m_harness = harness;
    }

  private:
    void StartApplication() override;
    void StopApplication() override;
    void SendMessage(uint32_t messageIndex);

    Ptr<Socket> m_socket;
    Ipv4Address m_peer;
    uint16_t m_port{0};
    uint32_t m_datagramBytes{0};
    double m_traceOffsetSec{0.0};
    ReplayHarness* m_harness{nullptr};
    std::vector<EventId> m_events;
};

class ReplayHarness
{
  public:
    ReplayHarness(std::vector<ScheduleRow> schedule,
                  std::string resultPath,
                  double traceOffsetSec)
        : m_resultPath(std::move(resultPath)),
          m_traceOffsetSec(traceOffsetSec)
    {
        m_states.reserve(schedule.size());
        for (auto& row : schedule)
        {
            MessageState state;
            state.row = std::move(row);
            m_states.push_back(std::move(state));
        }
    }

    void Install(Ptr<Node> trainNode,
                 Ptr<Node> remoteHost,
                 Ipv4Address remoteHostAddress,
                 uint16_t port,
                 uint32_t datagramBytes,
                 double simTimeSec)
    {
        if (datagramBytes <= EdgeFragmentHeader().GetSerializedSize())
        {
            throw std::runtime_error("packetSize is too small for edge fragment header");
        }
        for (const auto& state : m_states)
        {
            const double terminalSec = m_traceOffsetSec +
                                       (state.row.txMs + state.row.ttlMs) / 1000.0;
            if (terminalSec > simTimeSec)
            {
                throw std::runtime_error(
                    "simulation ends before message TTL; increase simTime or change trace offset");
            }
        }
        Ptr<UplinkReceiver> receiver = CreateObject<UplinkReceiver>();
        receiver->Configure(port, this);
        remoteHost->AddApplication(receiver);
        receiver->SetStartTime(Seconds(0.05));
        receiver->SetStopTime(Seconds(simTimeSec));

        Ptr<UplinkSender> sender = CreateObject<UplinkSender>();
        sender->Configure(remoteHostAddress, port, datagramBytes, m_traceOffsetSec, this);
        trainNode->AddApplication(sender);
        sender->SetStartTime(Seconds(0.05));
        sender->SetStopTime(Seconds(simTimeSec));
    }

    void UpdateRadio(uint16_t cellId, double rsrpTraceValue, double sinrDb)
    {
        m_latestCellId = cellId;
        m_latestRsrpTraceValue = rsrpTraceValue;
        m_latestSinrDb = sinrDb;
    }

    void SetHandoverActive(bool active)
    {
        m_handoverActive = active;
    }

    std::size_t Size() const { return m_states.size(); }
    const ScheduleRow& Row(uint32_t index) const { return m_states.at(index).row; }

    void BeginMessage(uint32_t index, uint32_t expectedFragments)
    {
        MessageState& state = m_states.at(index);
        state.sendAttempted = true;
        state.actualTxMs = RelativeNowMs();
        state.expectedFragments = expectedFragments;
        state.servingCell = m_latestCellId;
        state.rsrpTraceValue = m_latestRsrpTraceValue;
        state.sinrDb = m_latestSinrDb;
        state.handoverActive = m_handoverActive;
    }

    void RecordPacketSent(uint32_t index, uint32_t payloadBytes)
    {
        MessageState& state = m_states.at(index);
        ++state.packetsTx;
        state.txPayloadBytes += payloadBytes;
    }

    void RecordPacketReceived(uint32_t index,
                              uint32_t fragmentIndex,
                              uint32_t fragmentCount,
                              uint32_t payloadBytes)
    {
        if (index >= m_states.size())
        {
            return;
        }
        MessageState& state = m_states[index];
        if (fragmentCount != state.expectedFragments || fragmentIndex >= fragmentCount)
        {
            return;
        }
        if (!state.receivedFragments.insert(fragmentIndex).second)
        {
            return;
        }
        ++state.packetsRx;
        state.rxPayloadBytes += payloadBytes;
        state.receivedDelaySumMs += RelativeNowMs() - state.actualTxMs;
        if (state.packetsRx == state.expectedFragments)
        {
            state.completionRxMs = RelativeNowMs();
        }
    }

    void WriteResults() const
    {
        std::ofstream output(m_resultPath, std::ios::out);
        if (!output.is_open())
        {
            throw std::runtime_error("could not open network result CSV: " + m_resultPath);
        }
        output << "message_id,tx_time_ms,rx_time_ms,tx_bytes,rx_bytes,packets_tx,packets_rx,"
               << "lost_packets,mean_delay_ms,serving_cell,rsrp_dbm,sinr_db,handover_active,"
               << "status,rsrp_trace_value\n";
        output << std::fixed << std::setprecision(9);
        for (const auto& state : m_states)
        {
            const bool delivered = state.sendAttempted &&
                                   state.expectedFragments > 0 &&
                                   state.packetsRx == state.expectedFragments &&
                                   state.rxPayloadBytes == state.row.payloadBytes;
            const uint32_t lost = state.packetsTx >= state.packetsRx
                                      ? state.packetsTx - state.packetsRx
                                      : 0;
            const std::string status = delivered
                                           ? "DELIVERED"
                                           : (state.sendAttempted ? "PARTIAL_OR_LOST"
                                                                  : "NOT_SENT_SIMULATION_ENDED");
            output << state.row.messageId << ",";
            WriteOptional(output, state.actualTxMs);
            output << ",";
            WriteOptional(output, state.completionRxMs);
            output << "," << state.txPayloadBytes << ","
                   << state.rxPayloadBytes << ","
                   << state.packetsTx << ","
                   << state.packetsRx << ","
                   << lost << ",";
            if (state.packetsRx > 0)
            {
                output << state.receivedDelaySumMs / state.packetsRx;
            }
            output << "," << state.servingCell << ",,";
            WriteOptional(output, state.sinrDb);
            output << "," << (state.handoverActive ? 1 : 0) << ","
                   << status << ",";
            WriteOptional(output, state.rsrpTraceValue);
            output << "\n";
        }
    }

  private:
    friend class UplinkSender;

    double RelativeNowMs() const
    {
        return (Simulator::Now().GetSeconds() - m_traceOffsetSec) * 1000.0;
    }

    static void WriteOptional(std::ostream& output, double value)
    {
        if (std::isfinite(value))
        {
            output << value;
        }
    }

    std::vector<MessageState> m_states;
    std::string m_resultPath;
    double m_traceOffsetSec{0.0};
    uint16_t m_latestCellId{0};
    double m_latestRsrpTraceValue{std::numeric_limits<double>::quiet_NaN()};
    double m_latestSinrDb{std::numeric_limits<double>::quiet_NaN()};
    bool m_handoverActive{false};
};

inline void
UplinkReceiver::StartApplication()
{
    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    if (m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port)) < 0)
    {
        throw std::runtime_error("could not bind edge uplink receiver socket");
    }
    m_socket->SetRecvCallback(MakeCallback(&UplinkReceiver::HandleRead, this));
}

inline void
UplinkReceiver::StopApplication()
{
    if (m_socket)
    {
        m_socket->SetRecvCallback(MakeNullCallback<void, Ptr<Socket>>());
        m_socket->Close();
        m_socket = nullptr;
    }
}

inline void
UplinkReceiver::HandleRead(Ptr<Socket> socket)
{
    Address from;
    while (Ptr<Packet> packet = socket->RecvFrom(from))
    {
        EdgeFragmentHeader header;
        if (packet->GetSize() < header.GetSerializedSize())
        {
            continue;
        }
        packet->RemoveHeader(header);
        if (!header.IsValid() || m_harness == nullptr)
        {
            continue;
        }
        m_harness->RecordPacketReceived(header.GetMessageIndex(),
                                        header.GetFragmentIndex(),
                                        header.GetFragmentCount(),
                                        packet->GetSize());
    }
}

inline void
UplinkSender::StartApplication()
{
    if (m_harness == nullptr)
    {
        throw std::runtime_error("edge uplink sender lacks replay harness");
    }
    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    if (m_socket->Connect(InetSocketAddress(m_peer, m_port)) < 0)
    {
        throw std::runtime_error("could not connect edge uplink sender socket");
    }
    for (uint32_t index = 0; index < m_harness->Size(); ++index)
    {
        const double absoluteSec = m_traceOffsetSec + m_harness->Row(index).txMs / 1000.0;
        const Time delay = Seconds(absoluteSec) - Simulator::Now();
        if (delay.IsNegative())
        {
            throw std::runtime_error("schedule message is earlier than sender start time");
        }
        m_events.push_back(Simulator::Schedule(delay, &UplinkSender::SendMessage, this, index));
    }
}

inline void
UplinkSender::StopApplication()
{
    for (auto& event : m_events)
    {
        event.Cancel();
    }
    if (m_socket)
    {
        m_socket->Close();
        m_socket = nullptr;
    }
}

inline void
UplinkSender::SendMessage(uint32_t messageIndex)
{
    const ScheduleRow& row = m_harness->Row(messageIndex);
    const uint32_t headerBytes = EdgeFragmentHeader().GetSerializedSize();
    const uint32_t chunkLimit = m_datagramBytes - headerBytes;
    const uint32_t fragmentCount = static_cast<uint32_t>(
        (row.payloadBytes + chunkLimit - 1) / chunkLimit);
    m_harness->BeginMessage(messageIndex, fragmentCount);
    uint64_t remaining = row.payloadBytes;
    for (uint32_t fragmentIndex = 0; fragmentIndex < fragmentCount; ++fragmentIndex)
    {
        const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(remaining, chunkLimit));
        Ptr<Packet> packet = Create<Packet>(chunk);
        EdgeFragmentHeader header;
        header.Set(messageIndex, fragmentIndex, fragmentCount);
        packet->AddHeader(header);
        if (m_socket->Send(packet) >= 0)
        {
            m_harness->RecordPacketSent(messageIndex, chunk);
        }
        remaining -= chunk;
    }
}

} // namespace edgecomm
} // namespace ns3

#endif // EDGE_TRACE_REPLAY_V2_H
