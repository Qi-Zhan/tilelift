#include <hip/hip_runtime.h>
#include <stdint.h>

__global__ void raw_accessor_kernel(
    const int64_t nrow,
    const int64_t ncol,
          float *__restrict__ r,
    const float *__restrict__ m,
    const float *__restrict__ v)
{
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nrow) {
    float val = 0.0f;
    for (int64_t j = 0; j < ncol; j++) {
      val += m[i * ncol + j] * v[j];
    }
    r[i] = val;
  }
}

extern "C" void launch_hecbench_master_tensor_accessor_raw(
    float *r,
    const float *m,
    const float *v,
    int64_t nrow,
    int64_t ncol,
    int repeat) {
  (void)repeat;
  dim3 grid((nrow + 255) / 256);
  dim3 block(256);
  raw_accessor_kernel<<<grid, block>>>(nrow, ncol, r, m, v);
}
