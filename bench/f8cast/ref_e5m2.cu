#include <cuda_runtime.h>
#include <stdint.h>

__device__ inline float fp32_from_bits(uint32_t w) {
  return __uint_as_float((unsigned int)w);
}

__device__ inline uint32_t fp32_to_bits(float f) {
  return (uint32_t)__float_as_uint(f);
}

inline __device__ uint8_t fp8e5m2_from_fp32_value(float f) {
  constexpr uint32_t fp32_inf = UINT32_C(255) << 23;
  constexpr uint32_t fp8_max = UINT32_C(143) << 23;
  constexpr uint32_t denorm_mask = UINT32_C(134) << 23;

  uint32_t f_bits = fp32_to_bits(f);
  uint8_t result = 0u;
  const uint32_t sign = f_bits & UINT32_C(0x80000000);
  f_bits ^= sign;

  if (f_bits >= fp8_max) {
    result = f_bits > fp32_inf ? UINT8_C(0x7F) : UINT8_C(0x7C);
  } else {
    if (f_bits < (UINT32_C(113) << 23)) {
      f_bits =
          fp32_to_bits(fp32_from_bits(f_bits) + fp32_from_bits(denorm_mask));
      result = static_cast<uint8_t>(f_bits - denorm_mask);
    } else {
      uint32_t mant_odd = (f_bits >> 21) & 1;
      f_bits += ((uint32_t)(15 - 127) << 23) + 0xFFFFF;
      f_bits += mant_odd;
      result = static_cast<uint8_t>(f_bits >> 21);
    }
  }

  result |= static_cast<uint8_t>(sign >> 24);
  return result;
}

template <typename Td, typename Ts>
__global__ void ref_fp32_cvt_e5m2(
    Td* __restrict__ dst,
    const Ts* __restrict__ src,
    const int nelems) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nelems) {
    dst[i] = fp8e5m2_from_fp32_value(src[i]);
  }
}

extern "C" void launch_hecbench_master_f8cast_ref_e5m2_f32_u8(
    uint8_t* dst,
    const float* src,
    int nelems) {
  constexpr int block_size = 256;
  int grid = (nelems + block_size - 1) / block_size;
  ref_fp32_cvt_e5m2<uint8_t, float><<<grid, block_size>>>(dst, src, nelems);
}
