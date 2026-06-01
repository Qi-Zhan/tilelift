#include <hipcub/hipcub.hpp>
#include <hip/hip_runtime.h>

__global__ void attention_kernel1_blockReduce(
    const float *__restrict__ key,
    const float *__restrict__ query,
    float *__restrict__ dot_product,
    float *__restrict__ exp_sum,
    const int n,
    const int d) {
  int i = blockIdx.x;
  float sum = 0.0f;
  for (int j = threadIdx.x; j < d; j += blockDim.x)
    sum += key[i * d + j] * query[j];

  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    dot_product[i] = sum;
    atomicAdd(exp_sum, __expf(sum));
  }
}

extern "C" void launch_hecbench_master_attention_kernel1_block_reduce_f32(
    const float *key,
    const float *query,
    float *dot_product,
    float *exp_sum,
    int n,
    int d) {
  dim3 grid(n);
  dim3 block(256);
  attention_kernel1_blockReduce<<<grid, block>>>(
      key, query, dot_product, exp_sum, n, d);
}
