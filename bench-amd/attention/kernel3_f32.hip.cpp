#include <hip/hip_runtime.h>

__global__ void attention_kernel3(
    const float *__restrict__ score,
    const float *__restrict__ value,
    float *__restrict__ output,
    const int n,
    const int d) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < d) {
    float sum = 0;
    for (int i = 0; i < n; i++)
      sum += score[i] * value[i * d + j];
    output[j] = sum;
  }
}

extern "C" void launch_hecbench_master_attention_kernel3_f32(
    const float *score,
    const float *value,
    float *output,
    int n,
    int d) {
  constexpr int block_size = 256;
  dim3 grid((d + block_size - 1) / block_size);
  dim3 block(block_size);
  attention_kernel3<<<grid, block>>>(score, value, output, n, d);
}
