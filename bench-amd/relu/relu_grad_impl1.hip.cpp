// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

inline int divup(int count, int size) {
  return (count + size - 1) / size;
}

__global__ void ReluGrad_impl1(const half* __restrict__ gradient,
                               const half* __restrict__ feature,
                               half* __restrict__ backprop,
                               const int count) {
  int half2_count = count >> 1;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_device_threads = gridDim.x * blockDim.x;

  while (index < half2_count) {
    half2 gradient_h2 = reinterpret_cast<const half2*>(gradient)[index];
    half2 feature_h2 = reinterpret_cast<const half2*>(feature)[index];
    half2* p_backprop_h2 = reinterpret_cast<half2*>(backprop) + index;

    const half2 kZero_h2 = __float2half2_rn(0.f);
    half2 mask_h2 = __hgt2(feature_h2, kZero_h2);
    half2 backprop_h2 = __hmul2(mask_h2, gradient_h2);
    *p_backprop_h2 = backprop_h2;

    index += total_device_threads;
  }

  if ((count & 0x1) == 1 && index == half2_count) {
    half grad_h = gradient[count - 1];
    half feature_h = feature[count - 1];
    float grad_f = static_cast<float>(grad_h);
    float feature_f = static_cast<float>(feature_h);
    float backprop_f = (feature_f > 0) ? grad_f : 0;
    half backprop_h(backprop_f);
    backprop[count - 1] = backprop_h;
  }
}

extern "C" void launch_hecbench_master_relu_grad_impl1(
    const half* gradient,
    const half* feature,
    half* backprop,
    int count) {
  constexpr int kThreadInBlock = 256;
  int half_count = divup(count, 2);
  int kBlock = divup(half_count, kThreadInBlock);
  ReluGrad_impl1<<<kBlock, kThreadInBlock>>>(gradient, feature, backprop, count);
}
