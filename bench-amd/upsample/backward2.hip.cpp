#include <stdint.h>
#include <hip/hip_runtime.h>

template <class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__ void upsample_backward_kernel2(
    const float* __restrict__ dout,
    float* __restrict__ dx,
    uint64_t B,
    uint64_t C,
    uint64_t H,
    uint64_t W) {
  auto in_x = blockIdx.x * blockDim.x + threadIdx.x;
  auto in_y = blockIdx.y * blockDim.y + threadIdx.y;
  auto bc = blockIdx.z;

  if (in_x >= W || in_y >= H)
    return;

  auto b = bc / C;
  auto c = bc % C;
  auto W_out = W * 2;
  auto H_out = H * 2;

  const auto dout_base = dout + b * (C * H_out * W_out)
                              + c * (H_out * W_out)
                              + (in_y * 2) * W_out
                              + (in_x * 2);

  auto row0 = *(reinterpret_cast<const float2*>(dout_base));
  auto row1 = *(reinterpret_cast<const float2*>(dout_base + W_out));
  auto grad = row0.x + row0.y + row1.x + row1.y;

  dx[(b * C + c) * H * W + in_y * W + in_x] = grad;
}

extern "C" void launch_hecbench_master_upsample_backward2(
    float* dx,
    const float* dout,
    int B,
    int C,
    int H,
    int W) {
  constexpr int block_size = 16;
  dim3 block(block_size, block_size, 1);
  dim3 grid(ceil_div(W, block_size), ceil_div(H, block_size), B * C);
  upsample_backward_kernel2<<<grid, block>>>(dout, dx, B, C, H, W);
}
