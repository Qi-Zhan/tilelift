#include <stdint.h>
#include <hip/hip_runtime.h>

template<class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__
void silu_forward_kernel(const float* x, float* out, uint64_t N)
{
  uint64_t i = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= N) return;
  float x_val = x[i];
  out[i] = x_val / (1.0f + expf(-x_val));
}

extern "C" void launch_hecbench_master_silu_forward(
    const float* x,
    float* out,
    uint64_t N) {
  constexpr int block_size = 256;
  int n_blk = ceil_div(N, block_size);
  silu_forward_kernel<<<n_blk, block_size>>>(x, out, N);
}
