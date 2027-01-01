#include "ops.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bv {
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(string("CUDA: ") + cudaGetErrorString(e));
}
__device__ float unpack(float f) {
    return f;
}
__device__ float unpack(uint16_t b) {
    return __uint_as_float(unsigned(b) << 16);
}
__device__ float unpack(__half h) {
    return __half2float(h);
}
__device__ float load(Tensor t, size_t index) {
    if (t.type == DType::BF16)
        return unpack(static_cast<const uint16_t *>(t.data)[index]);
    if (t.type == DType::F16)
        return unpack(static_cast<const __half *>(t.data)[index]);
    return static_cast<const float *>(t.data)[index];
}
__device__ float warp_sum(float v) {
    for (int d = 16; d; d >>= 1)
        v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}
// Always launched with 256 threads. All threads receive the result.
template <bool Max = false> __device__ float reduce(float x) {
    __shared__ float partial[8];
    int lane = threadIdx.x & 31;
    for (int d = 16; d; d >>= 1) {
        float other = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, other) : x + other;
    }
    if (!lane)
        partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = lane < 8 ? partial[lane] : (Max ? -INFINITY : 0.f);
    __syncthreads();
    for (int d = 4; d; d >>= 1) {
        float other = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, other) : x + other;
    }
    return __shfl_sync(0xffffffff, x, 0);
}
struct Tokens {
    uint32_t id[8];
};
__global__ void lookup(Tensor t, Tokens tok, float *y) {
    for (int j = threadIdx.x; j < t.cols; j += blockDim.x)
        y[blockIdx.x * t.cols + j] = load(t, size_t(tok.id[blockIdx.x]) * t.cols + j);
}
__global__ void normalize(Tensor t, const float *x, float *y, float eps) {
    int off = blockIdx.x * t.cols;
    float ss = 0;
    for (int j = threadIdx.x; j < t.cols; j += blockDim.x)
        ss += x[off + j] * x[off + j];
    float inv = rsqrtf(reduce(ss) / t.cols + eps);
    for (int j = threadIdx.x; j < t.cols; j += blockDim.x)
        y[off + j] = x[off + j] * inv * load(t, j);
}
// Each warp loads one row once for up to eight prompt tokens. The arithmetic
// and reduction order per row are the same for prefill and decode.
template <class T, int R>
__global__ void project(const T *w, const float *x, float *y, int rows, int cols, int n) {
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= rows)
        return;
    w += size_t(row) * cols;
    float acc[R] = {};
    for (int j = lane; j < cols; j += 32) {
        float value = unpack(w[j]);
#pragma unroll
        for (int i = 0; i < R; i++)
            if (i < n)
                acc[i] = fmaf(value, x[i * cols + j], acc[i]);
    }
#pragma unroll
    for (int i = 0; i < R; i++)
        if (i < n) {
            float dot = warp_sum(acc[i]);
            if (!lane)
                y[i * rows + row] = dot;
        }
}
template <class T>
void matmul(const T *w, const float *x, float *y, int rows, int cols, int n, cudaStream_t stream) {
    int blocks = (rows + 7) / 8;
    if (n == 1)
        project<T, 1><<<blocks, 256, 0, stream>>>(w, x, y, rows, cols, n);
    else
        project<T, 8><<<blocks, 256, 0, stream>>>(w, x, y, rows, cols, n);
}
__global__ void rotate(float *x, int heads, int dim, int pos, const float *rotations) {
    int j = threadIdx.x;
    if (j >= dim / 2)
        return;
    float *p = x + blockIdx.x * dim + j;
    float a = p[0], b = p[dim / 2];
    auto rot = rotations + size_t(pos + blockIdx.x / heads) * dim;
    float c = rot[j], s = rot[dim / 2 + j];
    p[0] = a * c - b * s;
    p[dim / 2] = b * c + a * s;
}
__global__ void store_kv(const float *k, const float *v, float *ck, float *cv, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        ck[i] = k[i];
        cv[i] = v[i];
    }
}
__global__ void dot_scores(const float *q, const float *ck, float *scores, int heads, int stride,
                           int dim, int pos, int length) {
    int t = blockIdx.x * 8 + threadIdx.x / 32, i = blockIdx.y, lane = threadIdx.x % 32;
    if (t > pos + i / heads)
        return;
    int offset = (i % heads) / (heads / (stride / dim)) * dim;
    float dot = 0;
    auto key = ck + size_t(t) * stride + offset;
    for (int j = lane; j < dim; j += 32)
        dot = fmaf(q[i * dim + j], key[j], dot);
    dot = warp_sum(dot);
    if (!lane)
        scores[size_t(i) * length + t] = dot * rsqrtf(float(dim));
}
__global__ void mix(float *scores, const float *cv, float *y, int heads, int stride, int dim, int pos,
                    int length) {
    int i = blockIdx.x, last = pos + i / heads;
    int offset = (i % heads) / (heads / (stride / dim)) * dim;
    float *s = scores + size_t(i) * length;
    float m = -INFINITY;
    for (int j = threadIdx.x; j <= last; j += blockDim.x)
        m = fmaxf(m, s[j]);
    m = reduce<true>(m);
    float sum = 0;
    for (int j = threadIdx.x; j <= last; j += blockDim.x) {
        s[j] = expf(s[j] - m);
        sum += s[j];
    }
    sum = reduce(sum);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = 0;
        for (int j = 0; j <= last; j++)
            val = fmaf(s[j] / sum, cv[size_t(j) * stride + offset + d], val);
        y[i * dim + d] = val;
    }
}
template <bool Swi> __global__ void pointwise(float *x, const float *other, int size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < size)
        x[j] = Swi ? x[j] / (1.f + expf(-x[j])) * other[j] : x[j] + other[j];
}

#include "moe.cuh"

class Cuda final : public Ops {
    void *allocation = nullptr;
    float *table = nullptr;
    cudaStream_t stream = nullptr;
    std::unique_ptr<Ops> host;
    std::vector<float> staging;

  public:
    explicit Cuda(bool cpu_experts) {
        if (cpu_experts)
            host = cpu_ops();
    }
    ~Cuda() override {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (allocation)
            cudaFree(allocation);
    }
    float *prepare(Weights &w, size_t count, const std::vector<float> &rotations) override {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        size_t available, total;
        check(cudaMemGetInfo(&available, &total));
        size_t bytes = (count + rotations.size()) * sizeof(float) + w.bytes +
                       16 * (3 + w.blocks.size() * WeightCount);
        if (host) {
            bytes -= w.expert_bytes;
        } else {
            for (const auto &layer : w.moe)
                bytes += 32 + layer.experts.size() * (sizeof(Expert) + 3 * 16);
        }
        require(bytes + 128ull * 1024 * 1024 <= available,
                "insufficient free GPU memory including 128 MiB reserve");
        check(cudaMalloc(&allocation, bytes));
        auto *start = static_cast<float *>(allocation);
        table = start + count;
        check(cudaMemcpyAsync(table, rotations.data(), rotations.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        char *next = reinterpret_cast<char *>(table + rotations.size());
        auto upload = [&](Tensor &t) {
            next += (-uintptr_t(next)) & 15;
            check(cudaMemcpyAsync(next, t.data, t.bytes(), cudaMemcpyHostToDevice, stream));
            t.data = next;
            next += t.bytes();
        };
        bool tied = w.head.data == w.embedding.data;
        upload(w.embedding);
        upload(w.norm);
        if (tied)
            w.head = w.embedding;
        else
            upload(w.head);
        for (auto &block : w.blocks)
            for (auto &t : block)
                if (t.data)
                    upload(t);
        if (!host) {
            for (auto &layer : w.moe) {
                if (layer.experts.empty())
                    continue;
                upload(layer.router);
                for (auto &e : layer.experts) {
                    upload(e.gate);
                    upload(e.up);
                    upload(e.down);
                }
                next += (-uintptr_t(next)) & 15;
                layer.gpu = reinterpret_cast<Expert *>(next);
                auto size = layer.experts.size() * sizeof(Expert);
                check(cudaMemcpyAsync(next, layer.experts.data(), size, cudaMemcpyHostToDevice, stream));
                next += size;
            }
        }
        check(cudaStreamSynchronize(stream));
        if (!host)
            w.files.clear();
        return start;
    }
    void embed(Tensor w, const uint32_t *ids, int n, float *out) override {
        Tokens t{};
        for (int i = 0; i < n; i++)
            t.id[i] = ids[i];
        lookup<<<n, 256, 0, stream>>>(w, t, out);
    }
    void rms(Tensor t, const float *x, float *y, int n, float eps) override {
        normalize<<<n, 256, 0, stream>>>(t, x, y, eps);
    }
    void linear(Tensor t, const float *x, float *y, int n) override {
        switch (t.type) {
        case DType::BF16:
            matmul(static_cast<const uint16_t *>(t.data), x, y, t.rows, t.cols, n, stream);
            break;
        case DType::F16:
            matmul(static_cast<const __half *>(t.data), x, y, t.rows, t.cols, n, stream);
            break;
        case DType::F32:
            matmul(static_cast<const float *>(t.data), x, y, t.rows, t.cols, n, stream);
            break;
        }
    }
    void moe(const Plan &p, const MoeLayer &layer, const float *x, float *y, int n,
             float *scratch) override {
        if (host) {
            // Mapped experts stay on the host. Only normalised inputs and the
            // reduced residual cross PCIe, independent of the number selected.
            size_t states = size_t(n) * p.hidden;
            staging.resize(states * 2 + n * cpu_moe_stride(p));
            float *in = staging.data(), *out = in + states;
            read(in, x, states);
            host->moe(p, layer, in, out, n, out + states);
            check(cudaMemcpyAsync(y, out, states * sizeof(float), cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
            return;
        }
        linear(layer.router, x, scratch, n);
        int count = n * p.top_k;
        auto pairs = scratch + n * p.experts;
        auto act = pairs + 2 * count;
        auto down = act + size_t(count) * p.moe_ff;
        route<<<n, 256, 0, stream>>>(scratch, pairs, p.experts, p.top_k, p.normalize);
        expert_project<false>
            <<<dim3((p.moe_ff + 7) / 8, count), 256, 0, stream>>>(layer.gpu, pairs, p.top_k, x, act);
        expert_project<true>
            <<<dim3((p.hidden + 7) / 8, count), 256, 0, stream>>>(layer.gpu, pairs, p.top_k, act, down);
        expert_reduce<<<dim3((p.hidden + 255) / 256, n), 256, 0, stream>>>(pairs, down, y, p.top_k,
                                                                           p.hidden);
    }
    void rope(float *x, int n, int heads, int dim, int pos) override {
        rotate<<<n * heads, 256, 0, stream>>>(x, heads, dim, pos, table);
    }
    void attend(const Plan &p, int pos, int n, const float *q, const float *k, const float *v, float *ck,
                float *cv, float *scores, float *y) override {
        int count = n * p.kv();
        size_t offset = size_t(pos) * p.kv();
        store_kv<<<(count + 255) / 256, 256, 0, stream>>>(k, v, ck + offset, cv + offset, count);
        dim3 grid((pos + n + 7) / 8, n * p.heads);
        dot_scores<<<grid, 256, 0, stream>>>(q, ck, scores, p.heads, p.kv(), p.dim, pos, pos + n);
        mix<<<n * p.heads, 256, 0, stream>>>(scores, cv, y, p.heads, p.kv(), p.dim, pos, pos + n);
    }
    void add(float *x, const float *other, int size) override {
        pointwise<false><<<(size + 255) / 256, 256, 0, stream>>>(x, other, size);
    }
    void swiglu(float *x, const float *other, int size) override {
        pointwise<true><<<(size + 255) / 256, 256, 0, stream>>>(x, other, size);
    }
    void read(float *out, const float *x, int count) override {
        check(cudaGetLastError());
        check(cudaMemcpyAsync(out, x, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
};
} // namespace
std::unique_ptr<Ops> cuda_ops(bool cpu_experts) {
    return std::make_unique<Cuda>(cpu_experts);
}
} // namespace bv
