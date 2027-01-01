#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <omp.h>
#include <unistd.h>

namespace bv {
namespace {
template <typename T> inline float as_float(T v) {
    return float(v);
}
inline float as_float(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
template <class F> void typed(Tensor t, F f) {
    switch (t.type) {
    case DType::F32:
        f(static_cast<const float *>(t.data));
        break;
    case DType::BF16:
        f(static_cast<const uint16_t *>(t.data));
        break;
    case DType::F16:
        f(static_cast<const _Float16 *>(t.data));
        break;
    }
}

class Cpu final : public Ops {
    std::unique_ptr<float[]> memory;
    std::vector<float> table;

  public:
    Cpu() {
        if (!std::getenv("OMP_NUM_THREADS"))
            omp_set_num_threads(std::min(8, omp_get_max_threads()));
    }
    float *prepare(Weights &, size_t count, const std::vector<float> &rotations) override {
        table = rotations;
        long pages = sysconf(_SC_AVPHYS_PAGES);
        if (pages > 0)
            require(count * sizeof(float) < size_t(pages) * sysconf(_SC_PAGESIZE),
                    "insufficient free RAM for KV and scratch");
        memory.reset(new float[count]);
        return memory.get();
    }
    void embed(Tensor t, const uint32_t *ids, int n, float *dst) override {
        typed(t, [&](auto w) {
            for (int i = 0; i < n; i++)
                for (int j = 0; j < t.cols; j++)
                    dst[i * t.cols + j] = as_float(w[size_t(ids[i]) * t.cols + j]);
        });
    }
    void rms(Tensor t, const float *x, float *y, int n, float eps) override {
        typed(t, [&](auto w) {
            for (int i = 0; i < n; i++) {
                const int off = i * t.cols;
                float ss = 0;
#pragma omp simd reduction(+ : ss)
                for (int k = 0; k < t.cols; k++)
                    ss += x[off + k] * x[off + k];
                float a = 1.f / std::sqrt(ss / t.cols + eps);
                for (int k = 0; k < t.cols; k++)
                    y[off + k] = x[off + k] * a * as_float(w[k]);
            }
        });
    }
    void linear(Tensor t, const float *x, float *y, int n) override {
        typed(t, [&](auto w) {
#pragma omp parallel for schedule(static) if (size_t(t.rows) * t.cols >= 131072)
            for (int r = 0; r < t.rows; r++) {
                auto row = w + size_t(r) * t.cols;
                for (int i = 0; i < n; i++) {
                    auto in = x + i * t.cols;
                    float dot = 0;
#pragma omp simd reduction(+ : dot)
                    for (int k = 0; k < t.cols; k++)
                        dot += as_float(row[k]) * in[k];
                    y[i * t.rows + r] = dot;
                }
            }
        });
    }
    void moe(const Plan &p, const MoeLayer &layer, const float *x, float *y, int n,
             float *scratch) override {
        linear(layer.router, x, scratch, n);
        // CPU evaluates the selected experts serially, parallelising each matrix.
        auto gate = scratch + n * p.experts;
        auto up = gate + p.moe_ff;
        auto down = up + p.moe_ff;
        std::array<int, 1024> order;
        for (int i = 0; i < n; ++i, x += p.hidden, y += p.hidden) {
            auto logits = scratch + i * p.experts;
            std::iota(order.begin(), order.begin() + p.experts, 0);
            for (int j = 0; j < p.experts; ++j)
                require(std::isfinite(logits[j]), "non-finite router logits");
            std::partial_sort(
                order.begin(), order.begin() + p.top_k, order.begin() + p.experts,
                [&](int a, int b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
            float sum = 0, high = logits[order[0]];
            for (int j = 0; j < (p.normalize ? p.top_k : p.experts); ++j)
                sum += std::exp(logits[order[j]] - high);
            std::fill_n(y, p.hidden, 0.f);
            for (int j = 0; j < p.top_k; ++j) {
                const auto &e = layer.experts[order[j]];
                float prob = std::exp(logits[order[j]] - high) / sum;
                linear(e.gate, x, gate, 1);
                linear(e.up, x, up, 1);
                swiglu(gate, up, p.moe_ff);
                linear(e.down, gate, down, 1);
                for (int d = 0; d < p.hidden; ++d)
                    y[d] += prob * down[d];
            }
        }
    }
    void rope(float *x, int n, int heads, int dim, int pos) override {
        for (int j = 0; j < dim / 2; j++) {
            for (int i = 0; i < n; i++) {
                auto rot = table.data() + size_t(pos + i) * dim;
                const float c = rot[j], s = rot[dim / 2 + j];
                for (int h = 0; h < heads; h++) {
                    float *a = x + (i * heads + h) * dim + j;
                    float u = *a, v = a[dim / 2];
                    *a = u * c - v * s;
                    a[dim / 2] = v * c + u * s;
                }
            }
        }
    }
    void attend(const Plan &p, int pos, int n, const float *q, const float *k, const float *v, float *ck,
                float *cv, float *scores, float *y) override {
        size_t width = p.kv();
        std::copy_n(k, n * width, ck + pos * width);
        std::copy_n(v, n * width, cv + pos * width);
        float scale = 1.f / std::sqrt(float(p.dim));
#pragma omp parallel for schedule(static) if (size_t(n) * p.q() * (pos + n) >= 131072)
        for (int i = 0; i < n * p.heads; i++) {
            const int last = pos + i / p.heads;
            const int off = (i % p.heads) / (p.heads / p.kv_heads) * p.dim;
            float *s = scores + size_t(i) * (pos + n);
            float top = -INFINITY;
            for (int t = 0; t <= last; t++) {
                auto key = ck + width * t + off;
                float dot = 0;
#pragma omp simd reduction(+ : dot)
                for (int j = 0; j < p.dim; j++)
                    dot += q[i * p.dim + j] * key[j];
                s[t] = dot * scale;
                top = std::max(top, s[t]);
            }
            float sum = 0;
            for (int t = 0; t <= last; t++) {
                s[t] = std::exp(s[t] - top);
                sum += s[t];
            }
            float *out = y + i * p.dim;
            std::fill_n(out, p.dim, 0.f);
            for (int t = 0; t <= last; t++) {
                auto value = cv + width * t + off;
                float prob = s[t] / sum;
#pragma omp simd
                for (int j = 0; j < p.dim; j++)
                    out[j] += prob * value[j];
            }
        }
    }
    void add(float *x, const float *inc, int count) override {
        for (int i = 0; i < count; i++)
            x[i] += inc[i];
    }
    void swiglu(float *x, const float *up, int count) override {
        for (int i = 0; i < count; i++)
            x[i] = x[i] / (1.f + std::exp(-x[i])) * up[i];
    }
    void read(float *out, const float *x, int count) override { std::copy_n(x, count, out); }
};
} // namespace
std::unique_ptr<Ops> cpu_ops() {
    return std::make_unique<Cpu>();
}
} // namespace bv
