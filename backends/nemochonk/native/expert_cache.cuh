// Included inside the engine namespace. We retain read-only checkpoint maps
// for the lifetime of all host views. A slot holds both projections + scales.
constexpr size_t kWBytes = 4096 * 768 / 2;
constexpr size_t kSBytes = 4096 * 768 / 32;
constexpr size_t kPairBytes = 2 * (kWBytes + kSBytes);
constexpr size_t kGpuRing = 16;
// Only the auxiliary MTP proposal can use this path. A masked slot repeats
// a valid lookup with zero mass so the existing fixed-width kernel never
// dereferences a missing weight. Main-model verification is always exact.
__global__ void mask_draft_experts(uint32_t *ids, float *mass, unsigned mask, uint32_t safe) {
    unsigned i = threadIdx.x;
    if (i < 10 && (mask & (1u << i))) {
        ids[i] = safe;
        mass[i] = 0.0f;
    }
}
struct ExpertStore {
    uint32_t cpu_layers = 0;
    size_t requested_bytes = 0;
    bool cpu[74]{};
    bool host_embeddings = false;
#include "embedding_stage.cuh"
    uint8_t *arena = nullptr, *stage = nullptr;
    cudaEvent_t ready[kGpuRing]{};
    // Intrusive LRU keeps route processing O(number of selected experts).
    struct Slot {
        int key = -1, older = -1, newer = -1;
        uint64_t used = 0;
        unsigned score = 0;
        uint8_t *location = nullptr;
    };
    int oldest = -1, newest = -1;
    void touch(int idx) {
        auto &s = slots[idx];
        s.used = epoch;
        if (newest == idx)
            return;
        if (s.older >= 0)
            slots[s.older].newer = s.newer;
        else
            oldest = s.newer;
        slots[s.newer].older = s.older;
        s.older = newest;
        s.newer = -1;
        slots[newest].newer = idx;
        newest = idx;
    }
    std::vector<Slot> slots;
    std::vector<int> lookup;
    // Online past decode counts, kept only for this model instance. One point
    // is one quarter of a normal prompt hit, scaled by the history setting.
    unsigned history_weight = 0, draft_min_hits = 0;
    uint64_t draft_skipped = 0, draft_filtered = 0;
    uint32_t *early_ids = nullptr;
    bool mixed_duplex = false, trace_routes = false;
    std::vector<unsigned> history, recent;
    unsigned prior(int key) const {
        return history_weight && key >= 0 ? history[key] : 0u;
    }
    void begin_prompt() {
        for (size_t i = 0; i < history.size(); ++i) {
            history[i] = std::min(48u, history[i]/2 + recent[i]*history_weight);
            recent[i] = 0;
        }
        for (auto &s : slots)
            s.score = prior(s.key);
        if (history_weight)
            reorder();
        reset_host_rank();
    }
    uint64_t epoch = 0, hits = 0, misses = 0, evictions = 0, cpu_pairs = 0;
    size_t count = 0, offloaded = 0;
    bool enabled() const { return cpu_layers || requested_bytes; }
    bool on_cpu(size_t base) const { return cpu[base / 2048]; }
    uint8_t *allocation = nullptr;
    void clear() {
        if (copy_stream) {
            cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
        }
        for (auto &r : regions)
            close(r.fd);
        if (early_ids)
            cudaFreeHost(early_ids);
        if (embedding_rows)
            cudaFree(embedding_rows);
        if (host_arena)
            cudaFreeHost(host_arena);
        if (arena)
            cudaFree(arena);
        if (allocation)
            cudaFreeHost(allocation);
        for (auto e : ready)
            if (e)
                cudaEventDestroy(e);
        auto budget = requested_bytes;
        auto layers = cpu_layers;
        *this = ExpertStore{};
        requested_bytes = budget;
        cpu_layers = layers;
    }
    bool plan() {
        if (!enabled())
            return true;
        if (host_embeddings &&
            (!g.h_bank[kTail].data || g.h_bank[kTail].kind != kKindBf16 || g.h_bank[kTail].cols != kDim))
            return false;
        size_t n = 0, eligible = 0;
        for (size_t base = 0; base < kSlots; base += 2048) {
            if (!g.h_bank[base + 32].data)
                continue;
            cpu[base / 2048] = n++ < cpu_layers;
            if (!on_cpu(base) && !requested_bytes)
                continue;
            for (int i = 0; i < 1024; ++i) {
                const auto &v = g.h_bank[base + 32 + i];
                if (!v.data || !v.scale || v.kind != kKindMxfp4 || v.rows != ((i & 1) ? 768u : 4096u) ||
                    v.cols != ((i & 1) ? 4096u : 768u))
                    return false;
            }
            offloaded += 512;
            if (!on_cpu(base))
                eligible += 512;
        }
        if (n < cpu_layers || (requested_bytes && !eligible))
            return false;
        const size_t reserve = duplex ? lanes : 0;
        if (requested_bytes / kPairBytes < reserve)
            return false;
        count = std::min(eligible, requested_bytes / kPairBytes - reserve);
        if (requested_bytes && count < (g.mtp_depth_requested ? 50u : 10u))
            return false;
        if (cpu_layers)
            ink_init_expert_lut();
        return true;
    }
    bool alloc() {
        if (!count)
            return true;
        if (host_embeddings &&
            !check_cuda(cudaMalloc(&embedding_rows, embedding_capacity * kDim * sizeof(uint16_t)),
                        "input embedding rows"))
            return false;
        if (rank_prefill) {
            if (const char *v = std::getenv("BLOOD_HISTORY"))
                history_weight = std::clamp(std::atoi(v), 0, 32);
            if (history_weight) {
                history.resize(kSlots / 2);
                recent.resize(kSlots / 2);
            }
        }
        mixed_duplex = duplex && std::getenv("BLOOD_MIXED_DUPLEX") != nullptr;
        trace_routes = std::getenv("BLOOD_TRACE_ROUTES") != nullptr;
        if (g.mtp_depth_requested) {
            if (const char *v = std::getenv("BLOOD_DRAFT_MIN_HITS")) {
                int n = std::atoi(v);
                if (n > 0 && n < 10) draft_min_hits = n;
            }
        }
        if (g.mtp_depth_requested && std::getenv("BLOOD_EARLY_ROUTE") &&
            !check_cuda(cudaMallocHost(&early_ids, kVerifyMax * 10 * sizeof(uint32_t)),
                        "early verify routes"))
            return false;
        slots.resize(count);
        newest = static_cast<int>(count) - 1;
        oldest = 0;
        for (int i = 0; i <= newest; ++i) {
            slots[i].older = i - 1;
            slots[i].newer = i == newest ? -1 : i + 1;
        }
        lookup.assign(kSlots / 2, -1);
        if (!check_cuda(cudaMalloc(&arena, arena_bytes()), "cache slots") ||
            !check_cuda(cudaMallocHost(&allocation, kGpuRing * stride + page), "cache stage"))
            return false;
        for (size_t i = 0; i < count; ++i)
            slots[i].location = arena + i * kPairBytes;
        stage = reinterpret_cast<uint8_t *>(align_up(reinterpret_cast<uintptr_t>(allocation), page));
        for (auto &e : ready)
            if (!check_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cache event"))
                return false;
        return true;
    }
    // The stock files usually lay out both matrices and scales back to back.
    // Hint only that contiguous region, leaving other checkpoints and separate
    // buffers to normal file paging. Ignore unsupported advisory calls.
    static void hint(ExpertPair w) {
        uintptr_t p = reinterpret_cast<uintptr_t>(w.w1);
        if (!contiguous(w))
            return;
        static const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0)
            return;
        auto skip = p % static_cast<uintptr_t>(page_size);
        madvise(reinterpret_cast<void *>(p - skip), kPairBytes + skip, MADV_WILLNEED);
    }
#include "expert_io.cuh"
#include "expert_victims.cuh"
    // This runs after routing and before any consumer. Every nonresident
    // expert used by this launch is pinned until its two kernels are enqueued.
    bool prepare(size_t base, unsigned T, const uint32_t *ids, const uint16_t *low, float *out,
                 uint16_t *out_bf, bool early = false) {
        if (!enabled())
            return true;
        if (g.capturing || base >= kSlots || base % 2048 || !T || T > kMaxPrefillCap)
            return false;
        if (!on_cpu(base) && !count)
            return true;
        const unsigned pairs = T * 10;
        std::vector<uint32_t> routes(pairs);
        bool host = on_cpu(base);
        std::vector<uint16_t> input(host ? T * 768 : 0);
        if (early && (host || !early_ids || T > kVerifyMax))
            return false;
        if ((!early && !check_cuda(cudaMemcpyAsync(routes.data(), ids, pairs * 4, cudaMemcpyDeviceToHost,
                                                    g.stream), "route D2H")) ||
            (host && !check_cuda(cudaMemcpyAsync(input.data(), low, T * 768 * 2, cudaMemcpyDeviceToHost,
                                                 g.stream),
                                 "input D2H")) ||
            !check_cuda(cudaStreamSynchronize(g.stream), "route sync"))
            return false;
        if (early) std::copy_n(early_ids, pairs, routes.data());
        for (uint32_t e : routes)
            if (e >= 512)
                return false;
        const size_t first = base + 32;
        auto get = [&](unsigned e) {
            const auto &a = g.h_bank[first + 2 * e], &b = g.h_bank[first + 2 * e + 1];
            return ExpertPair{a.data, a.scale, b.data, b.scale};
        };
        if (host) {
            std::vector<ExpertPair> views;
            views.reserve(pairs);
            bool advised[512] = {};
            for (auto e : routes) {
                views.push_back(get(e));
                if (!advised[e]) {
                    hint(views.back());
                    advised[e] = true;
                }
            }
            std::vector<uint16_t> bf(out_bf ? pairs * 768 : 0);
            std::vector<float> fp(out ? pairs * 768 : 0);
            ink_host_experts(views.data(), input.data(), pairs, out ? fp.data() : nullptr,
                             out_bf ? bf.data() : nullptr);
            cpu_pairs += pairs;
            auto rc =
                out_bf
                    ? cudaMemcpyAsync(out_bf, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice, g.stream)
                    : cudaMemcpyAsync(out, fp.data(), fp.size() * 4, cudaMemcpyHostToDevice, g.stream);
            return check_cuda(rc, "expert result H2D") &&
                   check_cuda(cudaStreamSynchronize(g.stream), "expert result sync");
        }
        ++epoch;
        // Verification contains up to kVerifyMax rows. Keep those on the
        // decode path, including rollbacks. Scores affect residency only.
        const bool rank = rank_prefill && T > kVerifyMax;
        if (trace_routes) {
            fprintf(stderr, "%zu %u", base / 2048, T);
            for (auto id : routes) fprintf(stderr, " %u", id);
            fprintf(stderr, "\n");
        }
        if (rank && !in_prefill)
            begin_prompt();
        if (!rank && history_weight)
            for (auto e : routes) {
                auto &freq = recent[first / 2 + e];
                freq = std::min(48u, freq + 1);
            }
        in_prefill = rank;
        constexpr unsigned decode_score = 6 * kMaxPrefillCap;
        unsigned scores[512] = {};
        if (rank) {
            unsigned pos = 0;
            for (auto e : routes) {
                scores[e] += 4 + (pos / 10 + 16 >= T);
                ++pos;
            }
        }
        // If a draft would stall for cold reads, keep the subset already
        // in RAM or VRAM. Start cold groups normally to populate both tiers.
        if (base == kMtpBase && T == 1 && draft_min_hits && ids == g.d_expert_ids) {
            unsigned mask = 0, available = 0, safe = 0;
            for (unsigned j = 0; j < 10; ++j) {
                unsigned k = first / 2 + routes[j];
                if (lookup[k] >= 0 || (host_arena && cold_index[k] >= 0)) {
                    ++available;
                    safe = routes[j];
                } else {
                    mask |= 1u << j;
                }
            }
            if (mask && available >= draft_min_hits) {
                mask_draft_experts<<<1, 32, 0, g.stream>>>(g.d_expert_ids, g.d_expert_mass, mask, safe);
                for (unsigned j = 0; j < 10; ++j)
                    if ((mask >> j) & 1u) routes[j] = safe;
                draft_skipped += 10 - available;
                ++draft_filtered;
            }
        }
        // Mark all hits first, so an early miss cannot evict a later hit.
        bool seen[512] = {};
        std::vector<uint32_t> pending;
        for (auto e : routes) {
            if (seen[e])
                continue;
            seen[e] = true;
            int idx = lookup[first / 2 + e];
            if (idx >= 0) {
                slots[idx].score = rank ? scores[e] + prior(first / 2 + e) : decode_score;
                touch(idx);
                ++hits;
            } else
                pending.push_back(e);
        }
        if (pending.empty()) {
            if (rank)
                reorder();
            return true;
        }
        if (!finish_exchanges())
            return false;
        // Promote all selected host entries before any could be evicted.
        if (host_arena)
            std::stable_partition(pending.begin(), pending.end(),
                                  [&](unsigned e) { return cold_index[first / 2 + e] >= 0; });
        // Each small group has enough spare GPU slots to keep its entire
        // victim stream independent of uploads. RAM hits always go first.
        const bool overlap =
            duplex && pending.size() <= lanes &&
            (mixed_duplex || cold_index[first / 2 + pending.back()] >= 0);
        size_t lane = 0;
        std::vector<Transfer> work;
        work.reserve(pending.size());
        for (auto e : pending) {
            int idx = oldest;
            auto &victim = slots[idx];
            if (victim.used == epoch)
                return false;
            if (victim.key >= 0) {
                lookup[victim.key] = -1;
                ++evictions;
            }
            auto *ptr = victim.location;
            bool found;
            if (!exchange(static_cast<int>(first / 2 + e), victim, ptr, found, overlap ? lane++ : lanes))
                return false;
            victim.location = ptr;
            if (!found)
                work.push_back({ptr, get(e)});
            victim.score = rank ? scores[e] + prior(first / 2 + e) : decode_score;
            victim.key = static_cast<int>(first / 2 + e);
            touch(idx);
            lookup[victim.key] = static_cast<int>(idx);
            auto *v = &g.h_dev_bank[first + 2 * e];
            v[0] = {ptr, ptr + kWBytes, 4096, 768, kKindMxfp4, 0};
            ptr += kPairBytes / 2;
            v[1] = {ptr, ptr + kWBytes, 768, 4096, kKindMxfp4, 0};
        }
        if (!upload(work))
            return false;
        if (rank)
            reorder();
        // Only routed entries are dereferenced. A stale entry in a different
        // layer cannot be used without a fresh lookup and rebind.
        return check_cuda(cudaMemcpyAsync(g.d_bank + first, g.h_dev_bank + first, 1024 * sizeof(DevView),
                                          cudaMemcpyHostToDevice, g.stream),
                          "route table H2D");
    }
};
static ExpertStore expert_store;
