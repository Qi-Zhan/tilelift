#include <hip/hip_runtime.h>
#include <stdint.h>
#include "tensorAccessor.h"

__global__
void tensor_packed_accessor_kernel (
    PackedTensorAccessor64<float, 1, RestrictPtrTraits> r,
    PackedTensorAccessor64<float, 2, RestrictPtrTraits> m,
    PackedTensorAccessor64<float, 1, RestrictPtrTraits> v)
{
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < r.size(0)) {
    float val = 0.0f;
    for (int64_t j = 0; j < m.size(1); j++) {
      val += m[i][j] * v[j];
    }
    r[i] = val;
  }
}

extern "C" void launch_hecbench_master_tensor_accessor_packed(
    float *r,
    float *m,
    float *v,
    int64_t nrow,
    int64_t ncol,
    int repeat) {
  (void)repeat;
  const int64_t sizes[2] = {nrow, ncol};
  const int64_t strides[2] = {ncol, 1};
  PackedTensorAccessor64<float, 2, RestrictPtrTraits> m_acc(m, sizes, strides);
  PackedTensorAccessor64<float, 1, RestrictPtrTraits> v_acc(v, &ncol, strides + 1);
  PackedTensorAccessor64<float, 1, RestrictPtrTraits> r_acc(r, &nrow, strides + 1);
  dim3 grid((nrow + 255) / 256);
  dim3 block(256);
  tensor_packed_accessor_kernel<<<grid, block>>>(r_acc, m_acc, v_acc);
}
