#ifndef EDGE_TRACE_REPLAY_V3_H
#define EDGE_TRACE_REPLAY_V3_H

#include "ns3/application.h"
#include "ns3/header.h"
#include "ns3/inet-socket-address.h"
#include "ns3/ipv4-address.h"
#include "ns3/node.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include "ns3/socket.h"
#include "ns3/udp-socket-factory.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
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

struct ScheduleRowV3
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
    std::string representation;
    std::string component;
    std::string contentEncoding;
    uint64_t logicalPayloadBytes{0};
    double fragmentPacingMs{0.0};
};

inline std::vector<std::string>
SplitCsvLineV3(const std::string& line)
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

inline std::vector<ScheduleRowV3>
LoadScheduleCsvV3(const std::string& path)
{
    std::ifstream input(path);
    if (!input.is_open())
    {
        throw std::runtime_error("could not open schedule CSV: " + path);
    }
    const std::vector<std::string> expected = {
        "message_id", "source_message_id", "correlation_id", "scene_id", "frame_id", "t_tx_ms",
        "payload_type", "quality", "payload_size_bytes", "deadline_ms", "ttl_ms", "direction",
        "destination", "execution_target", "representation", "component", "content_encoding",
        "logical_payload_size_bytes", "fragment_pacing_ms"};
    std::string line;
    if (!std::getline(input, line) || SplitCsvLineV3(line) != expected)
    {
        throw std::runtime_error("schedule CSV header does not match P1 transport v3 contract");
    }
    std::vector<ScheduleRowV3> rows;
    std::unordered_set<std::string> messageIds;
    uint32_t lineNumber = 1;
    while (std::getline(input, line))
    {
        ++lineNumber;
        if (line.empty())
        {
            continue;
        }
        const auto values = SplitCsvLineV3(line);
        if (values.size() != expected.size())
        {
            throw std::runtime_error("invalid v3 schedule column count at line " +
                                     std::to_string(lineNumber));
        }
        ScheduleRowV3 row;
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
        row.representation = values[14];
        row.component = values[15];
        row.contentEncoding = values[16];
        row.logicalPayloadBytes = std::stoull(values[17]);
        row.fragmentPacingMs = std::stod(values[18]);
        if (row.messageId.empty() || !messageIds.insert(row.messageId).second)
        {
            throw std::runtime_error("empty or duplicate v3 message_id at line " +
                                     std::to_string(lineNumber));
        }
        if (row.direction != "UPLINK" || row.payloadType != "P1_OBJECT_METADATA")
        {
            throw std::runtime_error("v3 replay accepts only P1_OBJECT_METADATA UPLINK rows");
        }
        if (row.txMs < 0.0 || row.payloadBytes == 0 || row.logicalPayloadBytes == 0 ||
            row.deadlineMs <= 0.0 || row.ttlMs < row.deadlineMs ||
            !std::isfinite(row.fragmentPacingMs) || row.fragmentPacingMs <= 0.0)
        {
            throw std::runtime_error("invalid v3 time/size/pacing at line " +
                                     std::to_string(lineNumber));
        }
        rows.push_back(row);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const ScheduleRowV3& left,
                                                   const ScheduleRowV3& right) {
        if (left.txMs != right.txMs)
        {
            return left.txMs < right.txMs;
        }
        const int leftPriority = left.component == "CORE" ? 0 : 1;
        const int rightPriority = right.component == "CORE" ? 0 : 1;
        return leftPriority < rightPriority;
    });
    return rows;
}

class EdgeFragmentHeaderV3 : public Header
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::edgecomm::EdgeFragmentHeaderV3")
                                .SetParent<Header>()
                                .AddConstructor<EdgeFragmentHeaderV3>();
        return tid;
    }
    TypeId GetInstanceTypeId() const override { return GetTypeId(); }
    uint32_t GetSerializedSize() const override { return 16; }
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
    static constexpr uint32_t kMagic = 0x45335633; // E3V3
    uint32_t m_messageIndex{0};
    uint32_t m_fragmentIndex{0};
    uint32_t m_fragmentCount{0};
    bool m_valid{false};
};

struct MessageStateV3
{
    ScheduleRowV3 row;
    bool enqueued{false};
    bool sendAttempted{false};
    double enqueueMs{std::numeric_limits<double>::quiet_NaN()};
    double actualTxMs{std::numeric_limits<double>::quiet_NaN()};
    double lastTxMs{std::numeric_limits<double>::quiet_NaN()};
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

class ReplayHarnessV3;

class UplinkReceiverV3 : public Application
{
  public:
    void Configure(uint16_t port, ReplayHarnessV3* harness)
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
    ReplayHarnessV3* m_harness{nullptr};
};

struct QueuedFragmentV3
{
    uint32_t messageIndex{0};
    uint32_t fragmentIndex{0};
    uint32_t fragmentCount{0};
    uint32_t payloadBytes{0};
    double pacingMs{0.0};
};

class UplinkSenderV3 : public Application
{
  public:
    void Configure(Ipv4Address peer,
                   uint16_t port,
                   uint32_t datagramBytes,
                   double traceOffsetSec,
                   ReplayHarnessV3* harness)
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
    void EnqueueMessage(uint32_t messageIndex);
    void PumpOneFragment();
    Ptr<Socket> m_socket;
    Ipv4Address m_peer;
    uint16_t m_port{0};
    uint32_t m_datagramBytes{0};
    double m_traceOffsetSec{0.0};
    ReplayHarnessV3* m_harness{nullptr};
    std::vector<EventId> m_enqueueEvents;
    EventId m_pumpEvent;
    std::deque<QueuedFragmentV3> m_queue;
};

class ReplayHarnessV3
{
  public:
    ReplayHarnessV3(std::vector<ScheduleRowV3> schedule,
                    std::string resultPath,
                    std::string telemetryPath,
                    double traceOffsetSec,
                    double telemetrySampleMs,
                    double rollingWindowMs)
        : m_resultPath(std::move(resultPath)),
          m_telemetryPath(std::move(telemetryPath)),
          m_traceOffsetSec(traceOffsetSec),
          m_telemetrySampleMs(telemetrySampleMs),
          m_rollingWindowMs(rollingWindowMs)
    {
        if (m_telemetrySampleMs <= 0.0 || m_rollingWindowMs <= 0.0)
        {
            throw std::runtime_error("telemetry sample/window must be positive");
        }
        m_states.reserve(schedule.size());
        for (auto& row : schedule)
        {
            MessageStateV3 state;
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
        if (datagramBytes <= EdgeFragmentHeaderV3().GetSerializedSize())
        {
            throw std::runtime_error("packetSize is too small for v3 fragment header");
        }
        for (const auto& state : m_states)
        {
            const double terminalSec = m_traceOffsetSec +
                                       (state.row.txMs + state.row.ttlMs) / 1000.0;
            if (terminalSec > simTimeSec)
            {
                throw std::runtime_error("simulation ends before message TTL");
            }
        }
        m_telemetry.open(m_telemetryPath, std::ios::out);
        if (!m_telemetry.is_open())
        {
            throw std::runtime_error("could not open uplink telemetry CSV: " + m_telemetryPath);
        }
        m_telemetry << "time_ms,rolling_window_ms,tx_payload_bytes_window,"
                    << "rx_payload_bytes_window,rolling_tx_mbps,rolling_goodput_mbps,"
                    << "queue_bytes,queue_messages,oldest_queue_age_ms,serving_cell,"
                    << "sinr_db,handover_active\n";
        m_telemetry << std::fixed << std::setprecision(9);

        Ptr<UplinkReceiverV3> receiver = CreateObject<UplinkReceiverV3>();
        receiver->Configure(port, this);
        remoteHost->AddApplication(receiver);
        receiver->SetStartTime(Seconds(0.05));
        receiver->SetStopTime(Seconds(simTimeSec));
        Ptr<UplinkSenderV3> sender = CreateObject<UplinkSenderV3>();
        sender->Configure(remoteHostAddress, port, datagramBytes, m_traceOffsetSec, this);
        trainNode->AddApplication(sender);
        sender->SetStartTime(Seconds(0.05));
        sender->SetStopTime(Seconds(simTimeSec));

        const Time first = Seconds(m_traceOffsetSec) - Simulator::Now();
        m_telemetryEvent = Simulator::Schedule(
            first.IsNegative() ? Seconds(0.0) : first,
            &ReplayHarnessV3::SampleTelemetry,
            this);
    }

    void UpdateRadio(uint16_t cellId, double rsrpTraceValue, double sinrDb)
    {
        m_latestCellId = cellId;
        m_latestRsrpTraceValue = rsrpTraceValue;
        m_latestSinrDb = sinrDb;
    }
    void SetHandoverActive(bool active) { m_handoverActive = active; }
    std::size_t Size() const { return m_states.size(); }
    const ScheduleRowV3& Row(uint32_t index) const { return m_states.at(index).row; }

    void EnqueueMessage(uint32_t index, uint32_t expectedFragments)
    {
        MessageStateV3& state = m_states.at(index);
        state.enqueued = true;
        state.enqueueMs = RelativeNowMs();
        state.expectedFragments = expectedFragments;
        m_queueBytes += state.row.payloadBytes;
        ++m_queueMessages;
    }

    void BeginMessage(uint32_t index)
    {
        MessageStateV3& state = m_states.at(index);
        if (state.sendAttempted)
        {
            return;
        }
        state.sendAttempted = true;
        state.actualTxMs = RelativeNowMs();
        state.servingCell = m_latestCellId;
        state.rsrpTraceValue = m_latestRsrpTraceValue;
        state.sinrDb = m_latestSinrDb;
        state.handoverActive = m_handoverActive;
    }

    void RecordPacketSent(uint32_t index, uint32_t payloadBytes)
    {
        MessageStateV3& state = m_states.at(index);
        ++state.packetsTx;
        state.txPayloadBytes += payloadBytes;
        state.lastTxMs = RelativeNowMs();
        m_txEvents.emplace_back(RelativeNowMs(), payloadBytes);
        m_queueBytes = m_queueBytes >= payloadBytes ? m_queueBytes - payloadBytes : 0;
        if (state.packetsTx == state.expectedFragments && m_queueMessages > 0)
        {
            --m_queueMessages;
        }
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
        MessageStateV3& state = m_states[index];
        if (fragmentCount != state.expectedFragments || fragmentIndex >= fragmentCount ||
            !state.receivedFragments.insert(fragmentIndex).second)
        {
            return;
        }
        ++state.packetsRx;
        state.rxPayloadBytes += payloadBytes;
        state.receivedDelaySumMs += RelativeNowMs() - state.actualTxMs;
        m_rxEvents.emplace_back(RelativeNowMs(), payloadBytes);
        if (state.packetsRx == state.expectedFragments)
        {
            state.completionRxMs = RelativeNowMs();
        }
    }

    void WriteResults()
    {
        if (m_telemetryEvent.IsPending())
        {
            m_telemetryEvent.Cancel();
        }
        if (m_telemetry.is_open())
        {
            m_telemetry.flush();
            m_telemetry.close();
        }
        std::ofstream output(m_resultPath, std::ios::out);
        if (!output.is_open())
        {
            throw std::runtime_error("could not open network result CSV: " + m_resultPath);
        }
        output << "message_id,tx_time_ms,rx_time_ms,tx_bytes,rx_bytes,packets_tx,packets_rx,"
               << "lost_packets,mean_delay_ms,serving_cell,rsrp_dbm,sinr_db,handover_active,"
               << "status,rsrp_trace_value,representation,component,content_encoding,"
               << "logical_payload_size_bytes,fragment_pacing_ms,enqueue_time_ms,last_tx_time_ms\n";
        output << std::fixed << std::setprecision(9);
        for (const auto& state : m_states)
        {
            const bool delivered = state.sendAttempted && state.expectedFragments > 0 &&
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
            output << "," << state.txPayloadBytes << "," << state.rxPayloadBytes << ","
                   << state.packetsTx << "," << state.packetsRx << "," << lost << ",";
            if (state.packetsRx > 0)
            {
                output << state.receivedDelaySumMs / state.packetsRx;
            }
            output << "," << state.servingCell << ",,";
            WriteOptional(output, state.sinrDb);
            output << "," << (state.handoverActive ? 1 : 0) << "," << status << ",";
            WriteOptional(output, state.rsrpTraceValue);
            output << "," << state.row.representation << "," << state.row.component << ","
                   << state.row.contentEncoding << "," << state.row.logicalPayloadBytes << ","
                   << state.row.fragmentPacingMs << ",";
            WriteOptional(output, state.enqueueMs);
            output << ",";
            WriteOptional(output, state.lastTxMs);
            output << "\n";
        }
    }

  private:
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
    void PruneEvents(std::deque<std::pair<double, uint32_t>>& events, double nowMs)
    {
        while (!events.empty() && events.front().first < nowMs - m_rollingWindowMs)
        {
            events.pop_front();
        }
    }
    uint64_t SumBytes(const std::deque<std::pair<double, uint32_t>>& events) const
    {
        uint64_t total = 0;
        for (const auto& value : events)
        {
            total += value.second;
        }
        return total;
    }
    double OldestQueueAgeMs(double nowMs) const
    {
        double oldest = std::numeric_limits<double>::infinity();
        for (const auto& state : m_states)
        {
            if (state.enqueued && state.packetsTx < state.expectedFragments)
            {
                oldest = std::min(oldest, state.enqueueMs);
            }
        }
        return std::isfinite(oldest) ? std::max(0.0, nowMs - oldest) : 0.0;
    }
    void SampleTelemetry()
    {
        const double nowMs = RelativeNowMs();
        PruneEvents(m_txEvents, nowMs);
        PruneEvents(m_rxEvents, nowMs);
        const uint64_t tx = SumBytes(m_txEvents);
        const uint64_t rx = SumBytes(m_rxEvents);
        const double txMbps = static_cast<double>(tx) * 8.0 / (m_rollingWindowMs * 1000.0);
        const double rxMbps = static_cast<double>(rx) * 8.0 / (m_rollingWindowMs * 1000.0);
        m_telemetry << nowMs << "," << m_rollingWindowMs << "," << tx << "," << rx << ","
                    << txMbps << "," << rxMbps << "," << m_queueBytes << ","
                    << m_queueMessages << "," << OldestQueueAgeMs(nowMs) << ","
                    << m_latestCellId << ",";
        WriteOptional(m_telemetry, m_latestSinrDb);
        m_telemetry << "," << (m_handoverActive ? 1 : 0) << "\n";
        m_telemetry.flush();
        m_telemetryEvent = Simulator::Schedule(
            MilliSeconds(m_telemetrySampleMs), &ReplayHarnessV3::SampleTelemetry, this);
    }

    std::vector<MessageStateV3> m_states;
    std::string m_resultPath;
    std::string m_telemetryPath;
    double m_traceOffsetSec{0.0};
    double m_telemetrySampleMs{100.0};
    double m_rollingWindowMs{1000.0};
    std::ofstream m_telemetry;
    EventId m_telemetryEvent;
    std::deque<std::pair<double, uint32_t>> m_txEvents;
    std::deque<std::pair<double, uint32_t>> m_rxEvents;
    uint64_t m_queueBytes{0};
    uint32_t m_queueMessages{0};
    uint16_t m_latestCellId{0};
    double m_latestRsrpTraceValue{std::numeric_limits<double>::quiet_NaN()};
    double m_latestSinrDb{std::numeric_limits<double>::quiet_NaN()};
    bool m_handoverActive{false};
};

inline void
UplinkReceiverV3::StartApplication()
{
    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    if (m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port)) < 0)
    {
        throw std::runtime_error("could not bind v3 edge uplink receiver");
    }
    m_socket->SetRecvCallback(MakeCallback(&UplinkReceiverV3::HandleRead, this));
}

inline void
UplinkReceiverV3::StopApplication()
{
    if (m_socket)
    {
        m_socket->SetRecvCallback(MakeNullCallback<void, Ptr<Socket>>());
        m_socket->Close();
        m_socket = nullptr;
    }
}

inline void
UplinkReceiverV3::HandleRead(Ptr<Socket> socket)
{
    Address from;
    while (Ptr<Packet> packet = socket->RecvFrom(from))
    {
        EdgeFragmentHeaderV3 header;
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
UplinkSenderV3::StartApplication()
{
    if (m_harness == nullptr)
    {
        throw std::runtime_error("v3 uplink sender lacks replay harness");
    }
    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    if (m_socket->Connect(InetSocketAddress(m_peer, m_port)) < 0)
    {
        throw std::runtime_error("could not connect v3 edge uplink sender");
    }
    for (uint32_t index = 0; index < m_harness->Size(); ++index)
    {
        const double absoluteSec = m_traceOffsetSec + m_harness->Row(index).txMs / 1000.0;
        const Time delay = Seconds(absoluteSec) - Simulator::Now();
        if (delay.IsNegative())
        {
            throw std::runtime_error("v3 schedule message is earlier than sender start");
        }
        m_enqueueEvents.push_back(
            Simulator::Schedule(delay, &UplinkSenderV3::EnqueueMessage, this, index));
    }
}

inline void
UplinkSenderV3::StopApplication()
{
    for (auto& event : m_enqueueEvents)
    {
        event.Cancel();
    }
    if (m_pumpEvent.IsPending())
    {
        m_pumpEvent.Cancel();
    }
    m_queue.clear();
    if (m_socket)
    {
        m_socket->Close();
        m_socket = nullptr;
    }
}

inline void
UplinkSenderV3::EnqueueMessage(uint32_t messageIndex)
{
    const ScheduleRowV3& row = m_harness->Row(messageIndex);
    const uint32_t chunkLimit = m_datagramBytes - EdgeFragmentHeaderV3().GetSerializedSize();
    const uint32_t fragmentCount = static_cast<uint32_t>(
        (row.payloadBytes + chunkLimit - 1) / chunkLimit);
    m_harness->EnqueueMessage(messageIndex, fragmentCount);
    uint64_t remaining = row.payloadBytes;
    for (uint32_t fragmentIndex = 0; fragmentIndex < fragmentCount; ++fragmentIndex)
    {
        const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(remaining, chunkLimit));
        m_queue.push_back({messageIndex, fragmentIndex, fragmentCount, chunk, row.fragmentPacingMs});
        remaining -= chunk;
    }
    if (!m_pumpEvent.IsPending())
    {
        m_pumpEvent = Simulator::ScheduleNow(&UplinkSenderV3::PumpOneFragment, this);
    }
}

inline void
UplinkSenderV3::PumpOneFragment()
{
    if (m_queue.empty() || m_socket == nullptr)
    {
        return;
    }
    const QueuedFragmentV3 fragment = m_queue.front();
    m_queue.pop_front();
    m_harness->BeginMessage(fragment.messageIndex);
    Ptr<Packet> packet = Create<Packet>(fragment.payloadBytes);
    EdgeFragmentHeaderV3 header;
    header.Set(fragment.messageIndex, fragment.fragmentIndex, fragment.fragmentCount);
    packet->AddHeader(header);
    if (m_socket->Send(packet) >= 0)
    {
        m_harness->RecordPacketSent(fragment.messageIndex, fragment.payloadBytes);
    }
    if (!m_queue.empty())
    {
        m_pumpEvent = Simulator::Schedule(
            MilliSeconds(fragment.pacingMs), &UplinkSenderV3::PumpOneFragment, this);
    }
}

} // namespace edgecomm
} // namespace ns3

#endif // EDGE_TRACE_REPLAY_V3_H

