#include <hip/hip_runtime.h>
#include <math.h>

__global__ void attention_kernel2(
    const float *__restrict__ exp_sum,
    const float *__restrict__ dot_product,
    float *__restrict__ score,
    const int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    score[i] = __expf(dot_product[i]) / exp_sum[0];
}

extern "C" void launch_hecbench_master_attention_kernel2_f32(
    const float *exp_sum,
    const float *dot_product,
    float *score,
    int n) {
  constexpr int block_size = 256;
  dim3 grid((n + block_size - 1) / block_size);
  dim3 block(block_size);
  attention_kernel2<<<grid, block>>>(exp_sum, dot_product, score, n);
}
