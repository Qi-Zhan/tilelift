#include <stdint.h>
#include <hip/hip_runtime.h>

template<class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__
void silu_backward_kernel3(const float* dout, const float* x, float* dx, uint64_t N)
{
  uint64_t i = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  uint64_t vec_count = N / 4;
  if (i < vec_count) {
    float4 x4 = reinterpret_cast<const float4*>(x)[i];
    float4 do4 = reinterpret_cast<const float4*>(dout)[i];
    float4 sig4, grad_silu4;
    sig4.x = 1.0f / (1.0f + expf(-x4.x));
    sig4.y = 1.0f / (1.0f + expf(-x4.y));
    sig4.z = 1.0f / (1.0f + expf(-x4.z));
    sig4.w = 1.0f / (1.0f + expf(-x4.w));
    grad_silu4.x = sig4.x * (1.0f + x4.x * (1.0f - sig4.x));
    grad_silu4.y = sig4.y * (1.0f + x4.y * (1.0f - sig4.y));
    grad_silu4.z = sig4.z * (1.0f + x4.z * (1.0f - sig4.z));
    grad_silu4.w = sig4.w * (1.0f + x4.w * (1.0f - sig4.w));
    sig4.x = do4.x * grad_silu4.x;
    sig4.y = do4.y * grad_silu4.y;
    sig4.z = do4.z * grad_silu4.z;
    sig4.w = do4.w * grad_silu4.w;
    reinterpret_cast<float4*>(dx)[i] = sig4;
  }
  for (uint64_t j = 4 * vec_count + i; j < N; j += blockDim.x) {
    float x_val = x[j];
    float sig = 1.0f / (1.0f + expf(-x_val));
    float grad_silu = sig * (1.0f + x_val * (1.0f - sig));
    dx[j] = dout[j] * grad_silu;
  }
}

extern "C" void launch_hecbench_master_silu_backward3(
    const float* dout,
    const float* x,
    float* dx,
    uint64_t N) {
  constexpr int block_size = 256;
  int n_blk = ceil_div(N / 4, block_size);
  silu_backward_kernel3<<<n_blk, block_size>>>(dout, x, dx, N);
}
