#include <hip/hip_cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <hip/hip_runtime.h>

__global__ void attention_kernel1_warpReduce(
    const float *__restrict__ key,
    const float *__restrict__ query,
    float *__restrict__ dot_product,
    float *__restrict__ exp_sum,
    const int n,
    const int d) {
  namespace cg = cooperative_groups;
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  int i = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
  if (i < n) {
    float sum = 0.0f;
    for (int j = warp.thread_rank(); j < d; j += warp.size())
      sum += key[i * d + j] * query[j];
    sum = cg::reduce(warp, sum, cg::plus<float>{});
    if (warp.thread_rank() == 0) {
      dot_product[i] = sum;
      atomicAdd(exp_sum, __expf(sum));
    }
  }
}

extern "C" void launch_hecbench_master_attention_kernel1_warp_reduce_f32(
    const float *key,
    const float *query,
    float *dot_product,
    float *exp_sum,
    int n,
    int d) {
  dim3 grid((n + 7) / 8);
  dim3 block(256);
  attention_kernel1_warpReduce<<<grid, block>>>(
      key, query, dot_product, exp_sum, n, d);
}
