// Compact, exact BF16 input embeddings. IDs in the model, output logits,
// draft shortlist and KV state always remain in the original vocabulary.
// Only the indices passed to embedding lookup kernels are made row-local.
uint16_t *embedding_rows = nullptr;
size_t embedding_capacity = 0;
size_t embedding_bytes(size_t context) {
    embedding_capacity =
        host_embeddings ? std::max<size_t>(kVerifyMax, std::min<size_t>(context, kMaxPrefillCap)) : 0;
    return embedding_capacity * kDim * sizeof(uint16_t);
}
bool gather(const uint32_t *ids, size_t n) {
    const auto &host = g.h_bank[kTail];
    constexpr size_t bytes = kDim * sizeof(uint16_t);
    if (!ids || !embedding_rows || !n || n > embedding_capacity)
        return false;
    if (n == 1) {
        return ids[0] < host.rows &&
               check_cuda(cudaMemcpyAsync(embedding_rows, host.data + ids[0] * bytes, bytes,
                                          cudaMemcpyHostToDevice, g.stream),
                          "input embedding row");
    }
    std::vector<uint8_t> rows(n * bytes);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= host.rows)
            return false;
        memcpy(rows.data() + i * bytes, host.data + ids[i] * bytes, bytes);
    }
    return check_cuda(cudaMemcpyAsync(embedding_rows, rows.data(), rows.size(), cudaMemcpyHostToDevice,
                                      g.stream),
                      "input embedding rows") &&
           check_cuda(cudaStreamSynchronize(g.stream), "batch embeddings ready");
}
