// Copyright 2015 NVIDIA Corporation. All rights reserved.
// This software contains source code provided by NVIDIA Corporation.
// Adapted for TileLift. See THIRD_PARTY.md and the original NVIDIA notices.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include "kernels.h"

extern "C" void launch_hecbench_master_f16sp_native_fp32(
    const half2 *a,
    const half2 *b,
    float *result,
    size_t size,
    int grid) {
  cudaMemsetAsync(result, 0, sizeof(float));
  scalarProductKernel_native_fp32<<<grid, NUM_OF_THREADS>>>(a, b, result, size);
}
