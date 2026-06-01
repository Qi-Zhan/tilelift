#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define NUM_OF_BLOCKS 1048576
#define NUM_OF_THREADS 256

__device__ half2 half_max(const half2 a, const half2 b) {
  const half2 sub = __hsub2(a, b);
  const unsigned sign =
      (*reinterpret_cast<const unsigned *>(&sub)) & 0x80008000u;
  const unsigned sw = 0x00003210 | (((sign >> 21) | (sign >> 13)) * 0x11);
  const unsigned int res =
      __byte_perm(*reinterpret_cast<const unsigned *>(&a),
                  *reinterpret_cast<const unsigned *>(&b), sw);
  return *reinterpret_cast<const half2 *>(&res);
}

template <typename T>
__global__ void hmax(T const *__restrict__ const a,
                     T const *__restrict__ const b,
                     T *__restrict__ const r,
                     const size_t size) {
  for (size_t i = threadIdx.x + blockDim.x * blockIdx.x;
       i < size; i += blockDim.x * gridDim.x)
    r[i] = half_max(a[i], b[i]);
}

extern "C" void launch_hecbench_master_f16max_hmax_half2(
    const half2 *a,
    const half2 *b,
    half2 *r,
    size_t size) {
  hmax<half2><<<NUM_OF_BLOCKS, NUM_OF_THREADS>>>(a, b, r, size);
}
