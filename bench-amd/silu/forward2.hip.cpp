#include <stdint.h>
#include <hip/hip_runtime.h>

template<class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__
void silu_forward_kernel2(const float* x, float* out, uint64_t N)
{
  uint64_t i = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  uint64_t vec_count = N / 4;
  if (i < vec_count) {
    float4 x4 = reinterpret_cast<const float4*>(x)[i];
    float4 t4;
    t4.x = x4.x / (1.0f + expf(-x4.x));
    t4.y = x4.y / (1.0f + expf(-x4.y));
    t4.z = x4.z / (1.0f + expf(-x4.z));
    t4.w = x4.w / (1.0f + expf(-x4.w));
    reinterpret_cast<float4*>(out)[i] = t4;
  }
  for (uint64_t j = 4 * vec_count + i; j < N; j += blockDim.x) {
    float x_val = x[j];
    out[j] = x_val / (1.0f + expf(-x_val));
  }
}

extern "C" void launch_hecbench_master_silu_forward2(
    const float* x,
    float* out,
    uint64_t N) {
  constexpr int block_size = 256;
  int n_blk = ceil_div(N / 4, block_size);
  silu_forward_kernel2<<<n_blk, block_size>>>(x, out, N);
}
