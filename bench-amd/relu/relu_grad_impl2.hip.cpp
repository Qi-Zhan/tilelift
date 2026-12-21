// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

inline int divup(int count, int size) {
  return (count + size - 1) / size;
}

static constexpr int VectorSize = 8;

__global__ void ReluGrad_impl2(const half* __restrict__ gradient,
                               const half* __restrict__ feature,
                               half* __restrict__ backprop,
                               const int count) {
  int half8_count = count / VectorSize;
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index < half8_count) {
    float4 gradient_h8 = reinterpret_cast<const float4*>(gradient)[index];
    float4 feature_h8 = reinterpret_cast<const float4*>(feature)[index];
    float4* p_backprop_h8 = reinterpret_cast<float4*>(backprop) + index;

    half2* gradient_h2 = reinterpret_cast<half2*>(&gradient_h8);
    half2* feature_h2 = reinterpret_cast<half2*>(&feature_h8);
    float4 backprop_h8;
    half2* p_backprop_h2 = reinterpret_cast<half2*>(&backprop_h8);

    const half2 kZero_h2 = __float2half2_rn(0.f);

    for (int i = 0; i < VectorSize / 2; i++) {
      half2 mask_h2 = __hgt2(feature_h2[i], kZero_h2);
      half2 backprop_h2 = __hmul2(mask_h2, gradient_h2[i]);
      p_backprop_h2[i] = backprop_h2;
    }
    *p_backprop_h8 = backprop_h8;
  }

  int remaining_count = count % VectorSize;

  if (index < remaining_count) {
    half grad_h = gradient[half8_count * VectorSize + index];
    half feature_h = feature[half8_count * VectorSize + index];
    float grad_f = static_cast<float>(grad_h);
    float feature_f = static_cast<float>(feature_h);
    float backprop_f = (feature_f > 0) ? grad_f : 0;
    half backprop_h(backprop_f);
    backprop[half8_count * VectorSize + index] = backprop_h;
  }
}

extern "C" void launch_hecbench_master_relu_grad_impl2(
    const half* gradient,
    const half* feature,
    half* backprop,
    int count) {
  constexpr int kThreadInBlock = 256;
  int half_count = divup(count, VectorSize);
  int kBlock = divup(half_count, kThreadInBlock);
  ReluGrad_impl2<<<kBlock, kThreadInBlock>>>(gradient, feature, backprop, count);
}
