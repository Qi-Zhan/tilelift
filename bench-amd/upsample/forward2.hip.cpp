#include <stdint.h>
#include <hip/hip_runtime.h>

template <class T, class P>
T ceil_div(T dividend, P divisor) {
  return (dividend + divisor - 1) / divisor;
}

__global__ void upsample_forward_kernel2(
    const float* __restrict__ x,
    float* __restrict__ out,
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
  auto H_out = H * 2;
  auto W_out = W * 2;

  float val = x[(b * C + c) * H * W + in_y * W + in_x];
  float* out_base =
      out + (b * C + c) * H_out * W_out + (in_y * 2) * W_out + (in_x * 2);

  reinterpret_cast<float2*>(out_base)[0] = make_float2(val, val);
  reinterpret_cast<float2*>(out_base + W_out)[0] = make_float2(val, val);
}

extern "C" void launch_hecbench_master_upsample_forward2(
    float* out,
    const float* x,
    int B,
    int C,
    int H,
    int W) {
  constexpr int block_size = 16;
  dim3 block(block_size, block_size, 1);
  dim3 grid(ceil_div(W, block_size), ceil_div(H, block_size), B * C);
  upsample_forward_kernel2<<<grid, block>>>(x, out, B, C, H, W);
}
