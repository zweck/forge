// Exclusive pinned second tier. With duplex transfers, each lane has
// distinct spare GPU and CPU buffers. A host hit can exchange both pairs
// concurrently. Reuse is fenced before the next cache operation.
static constexpr size_t lanes = 4;
bool duplex = false, exchanging = false;
cudaStream_t copy_stream = nullptr;
uint8_t *spare_cpu[lanes]{}, *spare_gpu[lanes]{};
uint64_t concurrent = 0;
size_t arena_bytes() const {
    return (count + (duplex ? lanes : 0)) * kPairBytes;
}
bool finish_exchanges() {
    if (exchanging && !check_cuda(cudaStreamSynchronize(copy_stream), "finish demotions"))
        return false;
    exchanging = false;
    return true;
}
using Rank = std::tuple<unsigned, uint64_t, int>;
struct HostSlot {
    int key = -1;
    uint8_t *data = nullptr;
    Rank rank{};
};
uint64_t host_budget = 0, stamp = 0, demotions = 0;
uint8_t *host_arena = nullptr;
std::vector<HostSlot> cold;
std::vector<int> cold_index;
std::set<Rank> priority;
bool alloc_host() {
    if (!host_budget)
        return true;
    const size_t n = host_budget / kPairBytes;
    const size_t reserved = duplex ? lanes : 1;
    if (n <= reserved || !check_cuda(cudaMallocHost(&host_arena, n * kPairBytes), "host expert cache"))
        return false;
    if (duplex &&
        !check_cuda(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "demotion stream"))
        return false;
    for (size_t i = 0; i < reserved; ++i) {
        spare_cpu[i] = host_arena + i * kPairBytes;
        if (duplex)
            spare_gpu[i] = arena + (count + i) * kPairBytes;
    }
    cold.resize(n - reserved);
    cold_index.assign(kSlots / 2, -1);
    for (size_t i = 0; i < cold.size(); ++i) {
        auto &s = cold[i];
        s.data = host_arena + (i + reserved) * kPairBytes;
        s.rank = Rank{0, 0, static_cast<int>(i)};
        priority.insert(s.rank);
    }
    return true;
}
void reset_host_rank() {
    priority.clear();
    for (auto &s : cold) {
        std::get<0>(s.rank) = prior(s.key);
        priority.insert(s.rank);
    }
}
bool exchange(int key, const Slot &victim, uint8_t *&dst, bool &found, size_t lane) {
    found = false;
    if (!host_arena || victim.key < 0)
        return true;
    const int idx = cold_index[key];
    const bool hit = idx >= 0;
    auto &s = cold[hit ? idx : std::get<2>(*priority.begin())];
    if (!hit && victim.score < std::get<0>(s.rank))
        return true;
    const bool overlap = lane < lanes;
    auto &spare = spare_cpu[overlap ? lane : 0];
    auto *target = hit ? spare : s.data;
    auto *old = dst;
    if (overlap) {
        std::swap(dst, spare_gpu[lane]);
        exchanging = true;
        if (hit) ++concurrent;
    }
    if (!check_cuda(cudaMemcpyAsync(target, old, kPairBytes, cudaMemcpyDeviceToHost,
                                    overlap ? copy_stream : g.stream),
                    "demote expert"))
        return false;
    ++demotions;
    if (hit) {
        if (!check_cuda(cudaMemcpyAsync(dst, s.data, kPairBytes, cudaMemcpyHostToDevice, g.stream),
                        "promote expert"))
            return false;
        std::swap(spare, s.data);
        found = true;
        ++host_hits;
        ++misses;
    }
    priority.erase(s.rank);
    if (s.key >= 0)
        cold_index[s.key] = -1;
    s.key = victim.key;
    cold_index[s.key] = std::get<2>(s.rank);
    std::get<0>(s.rank) = victim.score;
    std::get<1>(s.rank) = ++stamp;
    priority.insert(s.rank);
    return true;
}
