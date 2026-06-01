#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

template <typename Td, typename Ts>
__global__ void fp32_cvt_e4m3(
    Td *__restrict__ dst,
    const Ts *__restrict__ src,
    const int nelems) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nelems) {
    dst[i] = __nv_cvt_float_to_fp8(src[i], __NV_SATFINITE, __NV_E4M3);
  }
}

extern "C" void launch_hecbench_master_f8cast_intrinsic_e4m3_f32_u8(
    uint8_t *dst,
    const float *src,
    int nelems) {
  constexpr int block_size = 256;
  int grid = (nelems + block_size - 1) / block_size;
  fp32_cvt_e4m3<uint8_t, float><<<grid, block_size>>>(dst, src, nelems);
}
