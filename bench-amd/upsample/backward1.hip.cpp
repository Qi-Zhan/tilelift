#include <stdint.h>
#include <hip/hip_runtime.h>

template<class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__ void upsample_backward_kernel(
    const float* __restrict__ dout,
          float* __restrict__ dx,
    uint64_t B, uint64_t C, uint64_t H, uint64_t W)
{
  auto flat_idx = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  auto img_in_size = H * W;
  if (flat_idx >= B * C * img_in_size) {
    return;
  }

  auto H_out = H*2;
  auto W_out = W*2;
  auto img_out_size = H_out * W_out;

  auto b = flat_idx / (C * img_in_size);
  auto c = (flat_idx / img_in_size) % C;
  auto i = (flat_idx / W) % H;
  auto j = flat_idx % W;

  // move pointers
  dx += b * C * img_in_size + c * img_in_size + i * W + j;
  dout += b * C * img_out_size + c * img_out_size + 2 * i * W_out + 2 * j;

  float dout_sum = 0.0f;
  for (int ii = 0; ii < 2; ii++) {
    for (int jj = 0; jj < 2; jj++) {
      dout_sum += dout[ii * W_out + jj];
    }
  }
  dx[0] = dout_sum;
}

extern "C" void launch_hecbench_master_upsample_backward1(
    float* dx,
    const float* dout,
    int B,
    int C,
    int H,
    int W) {
  constexpr int block_size = 256;
  int gridDim = ceil_div((uint64_t)B * C * H * W, block_size);
  upsample_backward_kernel<<<gridDim, block_size>>>(dout, dx, B, C, H, W);
}
