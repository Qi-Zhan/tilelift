#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
__global__ void base_elementwise_add_kernel(
    const __half* __restrict__ gA,
    const __half* __restrict__ gB,
          __half* __restrict__ gC,
    const size_t n)
{
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) gC[idx] = gA[idx] + gB[idx];
}

extern "C" void launch_hecbench_master_vadd_base_f16(
    const __half* dA,
    const __half* dB,
    __half* dC,
    size_t total)
{
  constexpr int TPB = 256;
  int grid = (total + TPB - 1) / TPB;
  base_elementwise_add_kernel<<<grid, TPB>>>(dA, dB, dC, total);
}
