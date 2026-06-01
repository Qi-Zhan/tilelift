#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipcub/hipcub.hpp>
#include "kernels.h"

extern "C" void launch_hecbench_master_f16sp_native_fp32(
    const half2 *a,
    const half2 *b,
    float *result,
    size_t size,
    int grid) {
  hipMemsetAsync(result, 0, sizeof(float));
  scalarProductKernel_native_fp32<<<grid, NUM_OF_THREADS>>>(a, b, result, size);
}
