// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>
#include <math.h>

__global__ void gelu_bias_loop_base_half_type_repaired_kernel(
    float* src,
    const float* bias,
    int width,
    int height)
{
  int x = blockIdx.x;
  int batch = blockIdx.y;

  int index = batch * width * height + x * width;
  for (int y = threadIdx.x; y < width; y = y + blockDim.x) {
    float v = src[index + y] + bias[y];
    float t = 0.5f * v * (1.0f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
    src[index + y] = t;
  }
}

extern "C" void launch_hecbench_master_gelu_base_half_type_repaired(
    float* src,
    const float* bias,
    int batch_size,
    int seq_len,
    int hidden_dim)
{
  constexpr int block_size = 128;
  dim3 block(block_size, 1);
  dim3 grid(seq_len, batch_size);
  gelu_bias_loop_base_half_type_repaired_kernel<<<grid, block>>>(src, bias, hidden_dim, seq_len);
}
