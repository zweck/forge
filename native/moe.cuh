// One block per token. Selected probabilities are optionally renormalised
// over top-k. Expert indices stay on device from routing through reduction.
__global__ void route(float *logits, float *pairs, int count, int k, bool norm) {
    int i = blockIdx.x;
    auto row = logits + i * count;
    auto out = pairs + i * k * 2;
    float value = -INFINITY;
    for (int e = threadIdx.x; e < count; e += blockDim.x)
        value = fmaxf(value, row[e]);
    float high = reduce<true>(value);
    float sum = 0;
    for (int e = threadIdx.x; e < count; e += blockDim.x)
        sum += expf(row[e] - high);
    sum = reduce(sum);
    __shared__ int winner;
    float chosen = 0;
    for (int j = 0; j < k; ++j) {
        value = -INFINITY;
        for (int e = threadIdx.x; e < count; e += blockDim.x)
            value = fmaxf(value, row[e]);
        float best = reduce<true>(value);
        if (!threadIdx.x)
            winner = count;
        __syncthreads();
        for (int e = threadIdx.x; e < count; e += blockDim.x)
            if (row[e] == best)
                atomicMin(&winner, e);
        __syncthreads();
        if (!threadIdx.x) {
            // Keep indices in bounds even on a malformed non-finite router.
            int index = winner == count ? 0 : winner;
            row[index] = -INFINITY;
            out[2 * j] = float(index);
            out[2 * j + 1] = expf(best - high);
            chosen += out[2 * j + 1];
        }
        __syncthreads();
    }
    if (!threadIdx.x)
        for (int j = 0; j < k; ++j)
            out[2 * j + 1] /= norm && isfinite(sum) ? chosen : sum;
}

template <bool Down>
__global__ void expert_project(const Expert *experts, const float *pairs, int k, const float *input,
                               float *output) {
    int lane = threadIdx.x % 32, r = blockIdx.x * 8 + threadIdx.x / 32;
    int slot = blockIdx.y;
    const auto &e = experts[int(pairs[2 * slot])];
    Tensor t = Down ? e.down : e.gate;
    if (r >= t.rows)
        return;
    auto x = input + size_t(Down ? slot : slot / k) * t.cols;
    float a = 0, b = 0;
    for (int j = lane; j < t.cols; j += 32) {
        size_t idx = size_t(r) * t.cols + j;
        a = fmaf(load(t, idx), x[j], a);
        if (!Down)
            b = fmaf(load(e.up, idx), x[j], b);
    }
    a = warp_sum(a);
    if (!Down)
        b = warp_sum(b);
    if (!lane)
        output[size_t(slot) * t.rows + r] = Down ? a : a / (1.f + expf(-a)) * b;
}

__global__ void expert_reduce(const float *pairs, const float *down, float *out, int k, int hidden) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden)
        return;
    float v = 0;
    for (int i = 0; i < k; ++i) {
        int slot = blockIdx.y * k + i;
        v = fmaf(pairs[2 * slot + 1], down[size_t(slot) * hidden + j], v);
    }
    out[blockIdx.y * hidden + j] = v;
}
