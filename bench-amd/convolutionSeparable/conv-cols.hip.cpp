// Copyright 1993-2010 NVIDIA Corporation. All rights reserved.
// This software contains source code provided by NVIDIA Corporation.
// Adapted for TileLift. See THIRD_PARTY.md and the original NVIDIA notices.
#include <hip/hip_runtime.h>
#include "conv.h"

#define COLUMNS_BLOCKDIM_X    16
#define COLUMNS_BLOCKDIM_Y    8
#define COLUMNS_RESULT_STEPS  8
#define COLUMNS_HALO_STEPS    1

__global__ void conv_cols(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const float *__restrict__ kernel,
    const int imageW,
    const int imageH,
    const int pitch)
{
  __shared__ float l_Data[COLUMNS_BLOCKDIM_X][(COLUMNS_RESULT_STEPS + 2 * COLUMNS_HALO_STEPS) * COLUMNS_BLOCKDIM_Y + 1];

  int gidX = blockIdx.x;
  int gidY = blockIdx.y;
  int lidX = threadIdx.x;
  int lidY = threadIdx.y;

  const int baseX = gidX * COLUMNS_BLOCKDIM_X + lidX;
  const int baseY = (gidY * COLUMNS_RESULT_STEPS - COLUMNS_HALO_STEPS) * COLUMNS_BLOCKDIM_Y + lidY;
  src += baseY * pitch + baseX;
  dst += baseY * pitch + baseX;

  #pragma unroll
  for(int i = COLUMNS_HALO_STEPS; i < COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS; i++)
    l_Data[lidX][lidY + i * COLUMNS_BLOCKDIM_Y] = src[i * COLUMNS_BLOCKDIM_Y * pitch];

  #pragma unroll
  for(int i = 0; i < COLUMNS_HALO_STEPS; i++)
    l_Data[lidX][lidY + i * COLUMNS_BLOCKDIM_Y] = (baseY + i * COLUMNS_BLOCKDIM_Y >= 0) ? src[i * COLUMNS_BLOCKDIM_Y * pitch] : 0;

  #pragma unroll
  for(int i = COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS; i < COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS + COLUMNS_HALO_STEPS; i++)
    l_Data[lidX][lidY + i * COLUMNS_BLOCKDIM_Y] = (baseY + i * COLUMNS_BLOCKDIM_Y < imageH) ? src[i * COLUMNS_BLOCKDIM_Y * pitch] : 0;

  __syncthreads();

  #pragma unroll
  for(int i = COLUMNS_HALO_STEPS; i < COLUMNS_HALO_STEPS + COLUMNS_RESULT_STEPS; i++) {
    float sum = 0;

    #pragma unroll
    for(int j = -KERNEL_RADIUS; j <= KERNEL_RADIUS; j++)
      sum += kernel[KERNEL_RADIUS - j] * l_Data[lidX][lidY + i * COLUMNS_BLOCKDIM_Y + j];

    dst[i * COLUMNS_BLOCKDIM_Y * pitch] = sum;
  }
}

extern "C" void launch_hecbench_master_convolution_separable_cols_f32(
    float *dst,
    const float *buffer,
    const float *kernel,
    int imageW,
    int imageH,
    int repeat) {
  (void)repeat;
  dim3 block(COLUMNS_BLOCKDIM_X, COLUMNS_BLOCKDIM_Y);
  dim3 grid(imageW / COLUMNS_BLOCKDIM_X, imageH / COLUMNS_RESULT_STEPS / COLUMNS_BLOCKDIM_Y);
  conv_cols<<<grid, block>>>(dst, buffer, kernel, imageW, imageH, imageW);
}
