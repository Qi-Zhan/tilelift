#include <hip/hip_cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <hip/hip_runtime.h>

__global__ void attention_kernel2_warpReduce(
    const float *__restrict__ exp_sum,
    const float *__restrict__ dot_product,
    const float *__restrict__ value,
    float *__restrict__ output,
    const int n,
    const int d) {
  namespace cg = cooperative_groups;
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  int j = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
  if (j < d) {
    float sum = 0.0f;
    for (int i = warp.thread_rank(); i < n; i += warp.size()) {
      float score = __expf(dot_product[i]) / exp_sum[0];
      sum += score * value[i * d + j];
    }
    sum = cg::reduce(warp, sum, cg::plus<float>{});
    if (warp.thread_rank() == 0)
      output[j] = sum;
  }
}

extern "C" void launch_hecbench_master_attention_kernel2_warp_reduce_f32(
    const float *exp_sum,
    const float *dot_product,
    const float *value,
    float *output,
    int n,
    int d) {
  dim3 grid((d + 7) / 8);
  dim3 block(256);
  attention_kernel2_warpReduce<<<grid, block>>>(
      exp_sum, dot_product, value, output, n, d);
}
