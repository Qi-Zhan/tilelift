#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

static constexpr int vec_size = 8;

__global__ void vectorized_elementwise_add_kernel(
    const __half* __restrict__ gA,
    const __half* __restrict__ gB,
          __half* __restrict__ gC,
    const size_t n)
{
  const int block_work_size = blockDim.x * vec_size;
  auto index = static_cast<size_t>(blockIdx.x) * block_work_size + threadIdx.x * vec_size;

  auto remaining = n - index;
  if (remaining < vec_size) {
    for (auto i = index; i < n; i++) {
      gC[i] = gA[i] + gB[i];
    }
  } else {
    auto a8 = *reinterpret_cast<const float4*>(gA + index);
    auto b8 = *reinterpret_cast<const float4*>(gB + index);

    auto a0 = *reinterpret_cast<__half2*>(&a8.x);
    auto a1 = *reinterpret_cast<__half2*>(&a8.y);
    auto a2 = *reinterpret_cast<__half2*>(&a8.z);
    auto a3 = *reinterpret_cast<__half2*>(&a8.w);
    auto b0 = *reinterpret_cast<__half2*>(&b8.x);
    auto b1 = *reinterpret_cast<__half2*>(&b8.y);
    auto b2 = *reinterpret_cast<__half2*>(&b8.z);
    auto b3 = *reinterpret_cast<__half2*>(&b8.w);

    float4 c8;
    *reinterpret_cast<__half2*>(&c8.x) = __hadd2(a0, b0);
    *reinterpret_cast<__half2*>(&c8.y) = __hadd2(a1, b1);
    *reinterpret_cast<__half2*>(&c8.z) = __hadd2(a2, b2);
    *reinterpret_cast<__half2*>(&c8.w) = __hadd2(a3, b3);
    *reinterpret_cast<float4*>(gC + index) = c8;
  }
}

extern "C" void launch_hecbench_master_vadd_vectorized_f16(
    const __half* dA,
    const __half* dB,
    __half* dC,
    size_t total)
{
  constexpr int TPB = 256;
  int block_work_size = TPB * vec_size;
  int grid = (total + block_work_size - 1) / block_work_size;
  vectorized_elementwise_add_kernel<<<grid, TPB>>>(dA, dB, dC, total);
}
