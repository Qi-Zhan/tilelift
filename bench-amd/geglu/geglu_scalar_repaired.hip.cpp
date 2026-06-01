#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float geglu_gelu(float x) {
  constexpr float kAlpha = M_SQRT1_2;
  return x * 0.5f * (1.0f + erf(x * kAlpha));
}

__global__ void geglu_scalar_repaired_kernel(
    float *out,
    const float *x_and_gate,
    int64_t n) {
  constexpr int DIM_LAST = 5120;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = n * DIM_LAST;
  if (idx < total) {
    int64_t row = idx / DIM_LAST;
    int64_t col = idx - row * DIM_LAST;
    float x = x_and_gate[(row * 2 + 0) * DIM_LAST + col];
    float gate = x_and_gate[(row * 2 + 1) * DIM_LAST + col];
    out[idx] = x * geglu_gelu(gate);
  }
}

extern "C" void launch_hecbench_master_geglu_scalar_repaired(
    float *out,
    const float *x_and_gate,
    int64_t n) {
  constexpr int threads = 256;
  int64_t total = n * 5120;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  geglu_scalar_repaired_kernel<<<blocks, threads>>>(out, x_and_gate, n);
}
