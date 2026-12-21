// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>

__global__ void gelu_bias_loop(__half *src, const __half *bias, int width,
                               int height) {
  int x = blockIdx.x;
  int y = threadIdx.x * 2;
  int batch = blockIdx.y;

  int index = batch * width * height + x * width;
  for (; y < width; y += blockDim.x * 2) {
    auto v_bias = ((half2 *)bias)[y >> 1];
    auto v_src = ((half2 *)src)[(index + y) >> 1];
    auto v = __hadd2(v_src, v_bias);
    auto t = __half22float2(v);
    t.x = (0.5f * t.x *
           (1.0f + tanhf(0.79788456f *
                         (t.x + 0.044715f * t.x * t.x * t.x))));
    t.y = (0.5f * t.y *
           (1.0f + tanhf(0.79788456f *
                         (t.y + 0.044715f * t.y * t.y * t.y))));
    ((half2 *)src)[(index + y) >> 1] = __float22half2_rn(t);
  }
}

extern "C" void launch_hecbench_master_gelu_optimized_half2(
    __half *src, const __half *bias, int batch_size, int seq_len,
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
  gelu_bias_loop<<<grid, block>>>(src, bias, hidden_dim, seq_len);
}
