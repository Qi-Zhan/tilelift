#include <stdint.h>
#include <hip/hip_runtime.h>

template<class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__
void silu_backward_kernel2(const float* dout, const float* x, float* dx, uint64_t N)
{
  uint64_t i = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= N) return;
  float x_val = x[i];
  float sig = 1.0f / (1.0f + expf(-x_val));
  float grad_silu = sig * (1.0f + x_val * (1.0f - sig));
  dx[i] = dout[i] * grad_silu;
}

extern "C" void launch_hecbench_master_silu_backward2(
    const float* dout,
    const float* x,
    float* dx,
    uint64_t N) {
  constexpr int block_size = 256;
  int n_blk = ceil_div(N, block_size);
  silu_backward_kernel2<<<n_blk, block_size>>>(dout, x, dx, N);
}
