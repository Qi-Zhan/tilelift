#include <cuda_runtime.h>
#include <stdint.h>

__global__ void rotary_f32_direct_kernel(
    float* out1,
    float* out2,
    const float* x1,
    const float* x2,
    const float* cos,
    const float* sin,
    int64_t numel)
{
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < numel) {
    float vx1 = x1[idx];
    float vx2 = x2[idx];
    float vc = cos[idx];
    float vs = sin[idx];
    out1[idx] = vx1 * vc - vx2 * vs;
    out2[idx] = vx1 * vs + vx2 * vc;
  }
}

extern "C" void launch_hecbench_master_rotary_f32_direct(
    float* out1,
    float* out2,
    const float* x1,
    const float* x2,
    const float* cos,
    const float* sin,
    int64_t numel)
{
  constexpr int block_size = 256;
  int64_t grid = (numel + block_size - 1) / block_size;
  rotary_f32_direct_kernel<<<grid, block_size>>>(
      out1, out2, x1, x2, cos, sin, numel);
}
