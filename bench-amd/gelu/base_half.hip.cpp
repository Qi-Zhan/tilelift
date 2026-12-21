// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>

__global__ void gelu_bias_loop_base(__half* src, const __half* bias, int width, int height)
{
  int x     = blockIdx.x;
  int batch = blockIdx.y;

  int   index = batch * width * height + x * width;
  for (int y = threadIdx.x; y < width; y = y + blockDim.x) {
    auto v_bias = bias[y];
    auto v_src  = src[index + y];
    auto v      = v_src + v_bias;
    auto t      = __half2float(v);
    t      = (0.5f * t * (1.0f + tanhf(0.79788456f * (t + 0.044715f * t * t * t))));
    src[index + y] = __float2half_rn(t);
  }
}

extern "C" void launch_hecbench_master_gelu_base_half(
    __half* src,
    const __half* bias,
    int batch_size,
    int seq_len,
    int hidden_dim) {
  int block_size;
  if (hidden_dim >= 4096)
    block_size = 512;
  else if (hidden_dim >= 2048)
    block_size = 256;
  else
    block_size = 128;
  dim3 block(block_size, 1);
  dim3 grid(seq_len, batch_size);
  gelu_bias_loop_base<<<grid, block>>>(src, bias, hidden_dim, seq_len);
}
