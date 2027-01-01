// Included inside ExpertStore. Read the exact checkpoint slices into the pinned
// ring. No expert re-encoding and no device-side layout changes are needed.
struct Mapping {
    uintptr_t start;
    size_t length;
    int fd;
};
std::vector<Mapping> regions;
unsigned workers = 0;
bool rank_prefill = false, in_prefill = false;
uint64_t direct_reads = 0, fallback_reads = 0, host_hits = 0;
static constexpr size_t page = 4096;
static constexpr size_t stride = kPairBytes + page;
static bool contiguous(ExpertPair w) {
    uintptr_t a = reinterpret_cast<uintptr_t>(w.w1);
    return reinterpret_cast<uintptr_t>(w.s1) == a + kWBytes &&
           reinterpret_cast<uintptr_t>(w.w2) == a + kPairBytes / 2 &&
           reinterpret_cast<uintptr_t>(w.s2) == a + kPairBytes / 2 + kWBytes;
}
uint8_t *read_direct(uint8_t *buf, ExpertPair w) const {
    if (!contiguous(w))
        return nullptr;
    const uintptr_t a = reinterpret_cast<uintptr_t>(w.w1);
    for (auto &r : regions) {
        if (a < r.start || a - r.start >= r.length || r.length - (a - r.start) < kPairBytes)
            continue;
        size_t at = a - r.start;
        size_t skip = at % page;
        ssize_t got;
        do {
            got = pread(r.fd, buf, skip ? stride : kPairBytes, at - skip);
        } while (got < 0 && errno == EINTR);
        return got >= static_cast<ssize_t>(kPairBytes + skip) ? buf + skip : nullptr;
    }
    return nullptr;
}
static void pack(uint8_t *p, ExpertPair w) {
    memcpy(p, w.w1, kWBytes);
    memcpy(p + kWBytes, w.s1, kSBytes);
    memcpy(p + kPairBytes / 2, w.w2, kWBytes);
    memcpy(p + kPairBytes / 2 + kWBytes, w.s2, kSBytes);
}
struct Transfer {
    uint8_t *dst;
    ExpertPair view;
    uint8_t *src = nullptr;
};
uint64_t staged = 0;
bool upload(std::vector<Transfer> &work) {
    if (!workers)
        for (auto &item : work)
            hint(item.view);
    const int batch = workers ? workers : 1;
    for (size_t j = 0; j < work.size(); j += batch) {
        const int n = std::min<size_t>(batch, work.size() - j);
        const uint64_t start = staged;
        for (int i = 0; i < n; ++i) {
            auto seq = start + i;
            if (seq >= kGpuRing &&
                !check_cuda(cudaEventSynchronize(ready[seq % kGpuRing]), "ring reuse"))
                return false;
        }
        // Each worker owns its range. Only the caller interacts with CUDA.
#pragma omp parallel for num_threads(n) if (n > 1) schedule(static)
        for (int i = 0; i < n; ++i) {
            auto &t = work[j + i];
            auto *buf = stage + ((start + i) % kGpuRing) * stride;
            t.src = workers ? read_direct(buf, t.view) : nullptr;
            if (!t.src)
                pack(buf, t.view);
        }
        for (int i = 0; i < n; ++i) {
            auto &t = work[j + i];
            const unsigned ring = staged % kGpuRing;
            if (t.src)
                ++direct_reads;
            else {
                ++fallback_reads;
                t.src = stage + ring * stride;
            }
            if (!check_cuda(cudaMemcpyAsync(t.dst, t.src, kPairBytes, cudaMemcpyHostToDevice, g.stream),
                            "expert upload") ||
                !check_cuda(cudaEventRecord(ready[ring], g.stream), "ring consumed"))
                return false;
            ++misses;
            ++staged;
        }
    }
    return true;
}
// Prefill processes a layer for many tokens at once. LRU alone would retain
// mostly the last layers. Order the full LRU by observed prompt frequency,
// breaking ties by recent suffix use. Decode resumes normal constant-time LRU.
void reorder() {
    std::vector<int> order;
    order.reserve(count);
    for (int i = oldest; i >= 0; i = slots[i].newer)
        order.push_back(i);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return slots[a].score < slots[b].score; });
    oldest = order.front();
    newest = order.back();
    for (size_t j = 0; j < count; ++j) {
        Slot &s = slots[order[j]];
        s.older = j ? order[j - 1] : -1;
        s.newer = j + 1 < count ? order[j + 1] : -1;
    }
}
