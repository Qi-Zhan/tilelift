#include <stdint.h>
#include <hip/hip_runtime.h>

template<class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__ void upsample_forward_kernel(
    const float* __restrict__ x,
          float* __restrict__ out,
    uint64_t B, uint64_t C, uint64_t H, uint64_t W)
{
  auto flat_idx = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  auto img_size = H * W;
  if (flat_idx >= B * C * img_size) {
    return;
  }

  auto H_out = H*2;
  auto W_out = W*2;
  auto img_out_size = H_out * W_out;

  auto b = flat_idx / (C * img_size);
  auto c = (flat_idx / img_size) % C;
  auto i = (flat_idx / W) % H;
  auto j = flat_idx % W;

  x   += b * C * img_size + c * img_size + i * W + j;
  out += b * C * img_out_size + c * img_out_size + 2 * i * W_out + 2 * j;

  float x_val = x[0];

  for (int ii = 0; ii < 2; ii++) {
    for (int jj = 0; jj < 2; jj++) {
      out[ii * W_out + jj] = x_val;
    }
  }
}

extern "C" void launch_hecbench_master_upsample_forward1(
    float* out,
    const float* x,
    int B,
    int C,
    int H,
    int W) {
  constexpr int block_size = 256;
  int gridDim = ceil_div((uint64_t)B * C * H * W, block_size);
  upsample_forward_kernel<<<gridDim, block_size>>>(x, out, B, C, H, W);
}
