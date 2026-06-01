#include <hip/hip_runtime.h>

__global__ void base_elementwise_add_f16_type_repaired_kernel(
    const float* __restrict__ gA,
    const float* __restrict__ gB,
          float* __restrict__ gC,
    const size_t n)
{
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    gC[idx] = gA[idx] + gB[idx];
  }
}

extern "C" void launch_hecbench_master_vadd_base_f16_type_repaired(
    const float* dA,
    const float* dB,
    float* dC,
    size_t total)
{
  constexpr int TPB = 256;
  int grid = (total + TPB - 1) / TPB;
  base_elementwise_add_f16_type_repaired_kernel<<<grid, TPB>>>(dA, dB, dC, total);
}
