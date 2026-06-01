#include <hip/hip_runtime.h>

__global__ void kernel_512_one_128(
  const float *__restrict__ A,
  const float *__restrict__ B,
  const float *__restrict__ bnBias,
  const float *__restrict__ bnScale,
        float *__restrict__ C)
{
  int tile = blockIdx.x, in_channel = threadIdx.x, line = threadIdx.y;
  int ind = line*128 + in_channel;

  extern __shared__ float shared_[];
  float *__restrict__ weights = shared_ + 512*4,
        *__restrict__ output = weights + 128*64,
        *__restrict__ input = shared_;
  float *__restrict__ bias = output + 4*128,
        *__restrict__ scale = bias + 128;

  for (int i = 0; i < 4; i++)
    input[ind + i*512] = A[tile*2048 + i*512 + ind];
  bias[in_channel] = bnBias[in_channel];
  scale[in_channel] = bnScale[in_channel];
  output[ind] = 0.0f;
  __syncthreads();

  for (int k = 0; k < 512; k += 64) {
    const float *B_start = B + k*128;
    for (int i = 0; i < 16; i++)
      weights[ind + i*512] = B_start[i*512 + ind];
    __syncthreads();

    const float *A_start = input + k;
    for (int p = 0; p < 64; p++) {
      output[ind] += A_start[line*512 + p] * weights[in_channel + p*128];
    }
    __syncthreads();
  }

  float *C_start = C + tile*512, res = scale[in_channel] * output[ind] + bias[in_channel];
  C_start[ind] = res > 0 ? res : 0;
}

extern "C" void launch_hecbench_master_resnet_kernel_512_one_128(
    const float *A,
    const float *B,
    const float *bnBias,
    const float *bnScale,
    float *C) {
  kernel_512_one_128<<<dim3(49), dim3(128, 4), (4*512 + 64*128 + 4*128 + 2*128)<<2>>>(
      A, B, bnBias, bnScale, C);
}
