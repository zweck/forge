// Compare stdout byte-for-byte across stock and patched ggml-cuda builds.
// Timings go to stderr. See docs/build.md for the build and run commands.
#include <ggml-alloc.h>
#include <ggml-cuda.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("GGML attention test failed");
}

double measure(ggml_backend_t backend, ggml_cgraph *graph) {
    for (int i = 0; i < 3; ++i)
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    auto start = std::chrono::steady_clock::now();
    constexpr int reps = 30;
    for (int i = 0; i < reps; ++i)
        check(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
        reps;
    return us;
}

void random_cache(ggml_tensor *tensor, std::mt19937 &rng) {
    // Limit host memory even for the 262K case.
    constexpr int dim = 256;
    int block = ggml_nrows(tensor) % 2048 == 0 ? 2048 : int(ggml_nrows(tensor));
    std::vector<float> chunk(dim * block);
    std::vector<unsigned char> packed(ggml_row_size(GGML_TYPE_Q4_0, dim) * block);
    check(ggml_nbytes(tensor) % packed.size() == 0);
    std::generate(chunk.begin(), chunk.end(), [&] { return (int(rng() % 2001) - 1000) / 1000.0f; });
    check(ggml_quantize_chunk(GGML_TYPE_Q4_0, chunk.data(), packed.data(), 0, block, dim, nullptr) ==
          packed.size());
    for (size_t i = 0; i < ggml_nbytes(tensor); i += packed.size())
        ggml_backend_tensor_set(tensor, packed.data(), i, packed.size());
}

void attention(ggml_backend_t backend, int n, std::mt19937 &rng) {
    constexpr int dim = 256, heads = 16, kv_heads = 2;
    auto next = [&] { return (int(rng() % 2001) - 1000) / 1000.0f; };
    auto ctx = ggml_init({8 * 1024 * 1024, nullptr, true});
    check(ctx != nullptr);
    auto q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 1, heads, 1);
    auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, dim, n, kv_heads);
    auto v = ggml_dup_tensor(ctx, k);
    auto m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1);
    auto out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / 16, 0, 0);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    check(ggml_backend_supports_op(backend, out));
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr);
    std::vector<float> values(dim * heads);
    std::generate(values.begin(), values.end(), next);
    ggml_backend_tensor_set(q, values.data(), 0, ggml_nbytes(q));
    random_cache(k, rng);
    random_cache(v, rng);
    std::vector<int> idx(n / 4);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int mode : {0, 1, 2, 3, 4, 5}) {
        std::vector<ggml_fp16_t> mask(n, ggml_fp32_to_fp16(-INFINITY));
        switch (mode) {
        case 0: // Dense
            std::fill(mask.begin(), mask.end(), 0);
            break;
        case 1: // Qwen4 selects 512 pools of 4 positions plus the unfinished tail.
            for (int i = 0; i < 512; ++i)
                for (int j = 0; j < 4; ++j)
                    mask[4 * idx[i] + j] = 0;
            mask[n - 1] = 0;
            break;
        case 2: // Warp and block boundaries
            mask[31] = mask[32] = mask[128] = mask[n - 1] = 0;
            break;
        case 3:
            mask[n - 1] = 0;
            break;
        case 4: // Nonzero finite bias must contribute.
            for (int i = 0; i < n; i += 257)
                mask[i] = ggml_fp32_to_fp16(next());
            break;
        case 5: // Nothing visible
            break;
        }
        ggml_flash_attn_ext_set_n_kv_max(out, mode == 0 ? 0 : 2051);
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        const double us = measure(backend, graph);
        ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        for (auto x : values)
            check(std::isfinite(x) && (mode != 5 || x == 0));
        std::fprintf(stderr, "context=%d mask=%d %.2f us\n", n, mode, us);
        check(std::fwrite(values.data(), 1, ggml_nbytes(out), stdout) == ggml_nbytes(out));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void score(ggml_backend_t backend, int n, int mode, std::mt19937 &rng) {
    auto ctx = ggml_init({8 * 1024 * 1024, nullptr, true});
    check(ctx != nullptr);
    auto q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 1);
    // Qwen4 uses the upper half of each cache row for the pooled key.
    int slots = 4 * n;
    auto k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, slots);
    auto pool = ggml_view_2d(ctx, k, 128, slots, k->nb[1], ggml_row_size(k->type, 128));
    auto ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    auto m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1);
    auto rows = ggml_get_rows(ctx, pool, ids);
    auto view = ggml_reshape_3d(ctx, rows, 128, 1, n);
    auto w = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1), 1.0f / std::sqrt(128.0f));
    auto out = ggml_lightning_indexer(ctx, q, view, w, m);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    // An explicit intermediate output must disable fusion.
    if (mode == 2)
        ggml_set_output(rows);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr);
    std::vector<float> x(512);
    std::generate(x.begin(), x.end(), [&] { return (int(rng() % 2001) - 1000) / 1000.0f; });
    ggml_backend_tensor_set(q, x.data(), 0, ggml_nbytes(q));
    random_cache(k, rng);
    std::vector<int32_t> idx(n);
    std::vector<ggml_fp16_t> mask(n);
    for (int i = 0; i < n; i++) {
        idx[i] = mode == 0 ? 4 * i + 3 : int(rng() % slots);
        if (i >= n - 13)
            mask[i] = ggml_fp32_to_fp16(-INFINITY);
    }
    ggml_backend_tensor_set(ids, idx.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    const double us = measure(backend, graph);
    std::vector<float> res(n);
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    for (int i = 0; i < n; i++)
        check(i < n - 13 ? std::isfinite(res[i]) : res[i] == -INFINITY);
    std::fprintf(stderr, "pools=%d mode=%d %.2f us\n", n, mode, us);
    check(std::fwrite(res.data(), 1, ggml_nbytes(out), stdout) == ggml_nbytes(out));
    if (mode == 2) {
        std::vector<float> first(128);
        ggml_backend_tensor_get(rows, first.data(), 0, 128 * sizeof(float));
        check(std::fwrite(first.data(), sizeof(float), 128, stdout) == 128);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
} // namespace

int main() {
    auto backend = ggml_backend_cuda_init(0);
    check(backend != nullptr);
    std::mt19937 rng(15);
    for (int n : {4096, 8192, 65536, 262144})
        attention(backend, n, rng);
    rng.seed(111);
    for (int n : {64, 1024, 1027, 65536})
        for (int mode : {0, 1, 2})
            score(backend, n, mode, rng);
    ggml_backend_free(backend);
}
