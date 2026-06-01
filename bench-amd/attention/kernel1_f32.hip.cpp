#include <hip/hip_runtime.h>
#include <math.h>

__global__
void attention_kernel1 (
    const float*__restrict__ key,
    const float*__restrict__ query,
    float*__restrict__ dot_product,
    float*__restrict__ exp_sum,
    const int n,
    const int d)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float sum = 0;
    for (int j = 0; j < d; j++)
      sum += key[i * d + j] * query[j];
    dot_product[i] = sum;
    atomicAdd(exp_sum, __expf(sum));
  }
}

extern "C" void launch_hecbench_master_attention_kernel1_f32(
    const float *key,
    const float *query,
    float *dot_product,
    float *exp_sum,
    int n,
    int d) {
  constexpr int block_size = 256;
  dim3 grid((n + block_size - 1) / block_size);
  dim3 block(block_size);
  attention_kernel1<<<grid, block>>>(key, query, dot_product, exp_sum, n, d);
}
