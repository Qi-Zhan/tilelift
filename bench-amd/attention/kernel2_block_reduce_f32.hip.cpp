#include <hipcub/hipcub.hpp>
#include <hip/hip_runtime.h>

__global__ void attention_kernel2_blockReduce(
    const float *__restrict__ exp_sum,
    const float *__restrict__ dot_product,
    const float *__restrict__ value,
    float *__restrict__ output,
    const int n,
    const int d) {
  int j = blockIdx.x;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float score = __expf(dot_product[i]) / exp_sum[0];
    sum += score * value[i * d + j];
  }
  using BlockReduce = hipcub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0)
    output[j] = sum;
}

extern "C" void launch_hecbench_master_attention_kernel2_block_reduce_f32(
    const float *exp_sum,
    const float *dot_product,
    const float *value,
    float *output,
    int n,
    int d) {
  dim3 grid(d);
  dim3 block(256);
  attention_kernel2_blockReduce<<<grid, block>>>(
      exp_sum, dot_product, value, output, n, d);
}
