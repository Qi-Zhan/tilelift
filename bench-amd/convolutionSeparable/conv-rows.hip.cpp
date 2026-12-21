// Copyright 1993-2010 NVIDIA Corporation. All rights reserved.
// This software contains source code provided by NVIDIA Corporation.
// Adapted for TileLift. See THIRD_PARTY.md and the original NVIDIA notices.
#include <hip/hip_runtime.h>
#include "conv.h"

#define ROWS_BLOCKDIM_X       16
#define ROWS_BLOCKDIM_Y       4
#define ROWS_RESULT_STEPS     8
#define ROWS_HALO_STEPS       1

__global__ void conv_rows(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const float *__restrict__ kernel,
    const int imageW,
    const int imageH,
    const int pitch)
{
  __shared__ float l_Data[ROWS_BLOCKDIM_Y][(ROWS_RESULT_STEPS + 2 * ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X];

  int gidX = blockIdx.x;
  int gidY = blockIdx.y;
  int lidX = threadIdx.x;
  int lidY = threadIdx.y;
  const int baseX = (gidX * ROWS_RESULT_STEPS - ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X + lidX;
  const int baseY = gidY * ROWS_BLOCKDIM_Y + lidY;

  src += baseY * pitch + baseX;
  dst += baseY * pitch + baseX;

  #pragma unroll
  for(int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++)
    l_Data[lidY][lidX + i * ROWS_BLOCKDIM_X] = src[i * ROWS_BLOCKDIM_X];

  #pragma unroll
  for(int i = 0; i < ROWS_HALO_STEPS; i++)
    l_Data[lidY][lidX + i * ROWS_BLOCKDIM_X] = (baseX + i * ROWS_BLOCKDIM_X >= 0) ? src[i * ROWS_BLOCKDIM_X] : 0;

  #pragma unroll
  for(int i = ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS + ROWS_HALO_STEPS; i++)
    l_Data[lidY][lidX + i * ROWS_BLOCKDIM_X] = (baseX + i * ROWS_BLOCKDIM_X < imageW) ? src[i * ROWS_BLOCKDIM_X] : 0;

  __syncthreads();

  #pragma unroll
  for(int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++) {
    float sum = 0;

    #pragma unroll
    for(int j = -KERNEL_RADIUS; j <= KERNEL_RADIUS; j++)
      sum += kernel[KERNEL_RADIUS - j] * l_Data[lidY][lidX + i * ROWS_BLOCKDIM_X + j];

    dst[i * ROWS_BLOCKDIM_X] = sum;
  }
}

extern "C" void launch_hecbench_master_convolution_separable_rows_f32(
    float *buffer,
    const float *src,
    const float *kernel,
    int imageW,
    int imageH,
    int repeat) {
  (void)repeat;
  dim3 block(ROWS_BLOCKDIM_X, ROWS_BLOCKDIM_Y);
  dim3 grid(imageW / ROWS_RESULT_STEPS / ROWS_BLOCKDIM_X, imageH / ROWS_BLOCKDIM_Y);
  conv_rows<<<grid, block>>>(buffer, src, kernel, imageW, imageH, imageW);
}
