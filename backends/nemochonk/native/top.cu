// CUDA transport for the Blood decoder. One score per vocabulary entry.
// Tie-break by lowest token ID. Any non-finite score invalidates the batch.
#include <chrono>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <stdio.h>

struct Pick {
  float score;
  uint32_t token;
};
__device__ Pick better(Pick a, Pick b) {
  return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}
template <bool final>
__global__ void select_top(const float *x, const Pick *partial, Pick *out) {
  __shared__ Pick buf[256];
  unsigned lane = threadIdx.x;
  Pick v = {-CUDART_INF_F, UINT32_MAX};
  if constexpr (final) {
    v = partial[lane];
  } else {
    for (unsigned i = blockIdx.x * 256 + lane; i < 262144; i += 65536) {
      Pick p = {x[i], i};
      if (!isfinite(p.score))
        p = {CUDART_INF_F, UINT32_MAX};
      v = better(v, p);
    }
  }
  buf[lane] = v;
  for (int s = 128; s; s /= 2) {
    __syncthreads();
    if (lane < s)
      buf[lane] = better(buf[lane], buf[lane + s]);
  }
  if (!lane)
    out[blockIdx.x] = buf[0];
}

#define TRY(op)                                                                \
  do {                                                                         \
    cudaError_t rc = (op);                                                     \
    if (rc != cudaSuccess) {                                                   \
      fprintf(stderr, "%s failed (%s)\n", #op, cudaGetErrorString(rc));        \
      goto done;                                                               \
    }                                                                          \
  } while (0)
extern "C" uint64_t ink_cuda_top(const float *x, size_t len, uint64_t n,
                                 float *times, size_t nt) {
  if (len != 262144 || !n || nt != 2)
    return UINT32_MAX;
  float *dx = nullptr;
  Pick *parts = nullptr, winner = {};
  uint64_t result = UINT32_MAX;
  cudaEvent_t start = nullptr, end = nullptr;
  cudaStream_t stream = nullptr;
  using clock = std::chrono::steady_clock;
  clock::time_point t0;
  size_t available, total;
  TRY(cudaMemGetInfo(&available, &total));
  if (available < 512UL * 1024 * 1024)
    return UINT32_MAX;
  TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  TRY(cudaEventCreate(&start));
  TRY(cudaEventCreate(&end));
  TRY(cudaMalloc(&dx, len * sizeof(float)));
  TRY(cudaMalloc(&parts, 257 * sizeof(Pick)));
  TRY(cudaMemcpyAsync(dx, x, len * sizeof(float), cudaMemcpyHostToDevice,
                      stream));
  for (uint64_t j = 0; j < n + 2; ++j) {
    if (j == 1)
      TRY(cudaEventRecord(start, stream));
    if (j == n + 1) {
      TRY(cudaEventRecord(end, stream));
      TRY(cudaEventSynchronize(end));
      TRY(cudaEventElapsedTime(times, start, end));
      times[0] *= 1000.f / n;
      t0 = clock::now();
      TRY(cudaMemcpyAsync(dx, x, len * sizeof(float), cudaMemcpyHostToDevice,
                          stream));
    }
    select_top<false><<<256, 256, 0, stream>>>(dx, nullptr, parts);
    select_top<true><<<1, 256, 0, stream>>>(nullptr, parts, parts + 256);
    TRY(cudaPeekAtLastError());
  }
  TRY(cudaMemcpyAsync(&winner, parts + 256, sizeof(Pick),
                      cudaMemcpyDeviceToHost, stream));
  TRY(cudaStreamSynchronize(stream));
  times[1] =
      std::chrono::duration<float, std::micro>(clock::now() - t0).count();
  result = winner.token;
done:
  if (parts)
    cudaFree(parts);
  if (dx)
    cudaFree(dx);
  if (start)
    cudaEventDestroy(start);
  if (end)
    cudaEventDestroy(end);
  if (stream)
    cudaStreamDestroy(stream);
  return result;
}

// One warp per (head, value column). Four keys per lane. Recurrent
// state lives transposed on device, so each load is coalesced.
__device__ float sum_warp(float x) {
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    x += __shfl_xor_sync(0xffffffff, x, offset);
  return x;
}
__global__ void transition(float *state, const float *input, float *y) {
  int lane = threadIdx.x & 31;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int h = col / 64;
  float a[4];
#pragma unroll
  for (int j = 0; j < 4; j++)
    a[j] = state[col * 128 + j * 32 + lane] * input[16968 + h];
#pragma unroll
  for (int r = 0; r < 3; r++) {
    int m = h * 3 + r;
    float key[4], pred = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      key[j] = input[3072 + m * 128 + j * 32 + lane];
      pred += key[j] * a[j];
    }
    float delta =
        input[16896 + m] * (input[12288 + m * 64 + col % 64] - sum_warp(pred));
#pragma unroll
    for (int j = 0; j < 4; j++)
      a[j] += key[j] * delta;
  }
  float z = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    state[col * 128 + j * 32 + lane] = a[j];
    z += input[h * 128 + j * 32 + lane] * a[j];
  }
  z = sum_warp(z);
  if (!lane)
    y[col] = z;
}
extern "C" uint64_t ink_cuda_delta(float *state, size_t ns, const float *input,
                                   size_t ni, float *y, size_t ny, uint64_t n,
                                   float *times, size_t nt) {
  if (ns != 196608 || ni != 16992 || ny != 1536 || !n || nt != 2)
    return 0;
  float *device = nullptr, *di = nullptr, *dy = nullptr;
  cudaEvent_t start = nullptr, end = nullptr;
  cudaStream_t stream = nullptr;
  uint64_t ok = 0;
  size_t available, total;
  using clock = std::chrono::steady_clock;
  clock::time_point t0;
  TRY(cudaMemGetInfo(&available, &total));
  if (available < 512UL * 1024 * 1024)
    return 0;
  TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  TRY(cudaEventCreate(&start));
  TRY(cudaEventCreate(&end));
  TRY(cudaMalloc(&device, (ns + ni + ny) * 4));
  di = device + ns;
  dy = di + ni;
  t0 = clock::now();
  TRY(cudaMemcpyAsync(device, state, ns * 4, cudaMemcpyHostToDevice, stream));
  TRY(cudaMemcpyAsync(di, input, ni * 4, cudaMemcpyHostToDevice, stream));
  TRY(cudaEventRecord(start, stream));
  for (uint64_t i = 0; i < n; i++)
    transition<<<384, 128, 0, stream>>>(device, di, dy);
  TRY(cudaPeekAtLastError());
  TRY(cudaEventRecord(end, stream));
  TRY(cudaMemcpyAsync(state, device, ns * 4, cudaMemcpyDeviceToHost, stream));
  TRY(cudaMemcpyAsync(y, dy, ny * 4, cudaMemcpyDeviceToHost, stream));
  TRY(cudaStreamSynchronize(stream));
  times[1] =
      std::chrono::duration<float, std::micro>(clock::now() - t0).count();
  TRY(cudaEventElapsedTime(times, start, end));
  times[0] *= 1000.f / n;
  ok = 1;
done:
  if (device)
    cudaFree(device);
  if (start)
    cudaEventDestroy(start);
  if (end)
    cudaEventDestroy(end);
  if (stream)
    cudaStreamDestroy(stream);
  return ok;
}
