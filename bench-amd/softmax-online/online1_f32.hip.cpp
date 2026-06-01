#include <hip/hip_cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <type_traits>

struct SumMax {
  float maxval;
  float sum;
};

__device__ __forceinline__ SumMax reduce_sum_max_op(SumMax a, SumMax b) {
  bool a_bigger = a.maxval > b.maxval;
  SumMax bigger_m = a_bigger ? a : b;
  SumMax smaller_m = a_bigger ? b : a;
  SumMax res;
  res.maxval = bigger_m.maxval;
  res.sum = bigger_m.sum + smaller_m.sum * expf(smaller_m.maxval - bigger_m.maxval);
  return res;
}

__global__ void softmax_forward_online_kernel(float *out,
                                              const float *inp,
                                              int N,
                                              int C) {
  namespace cg = cooperative_groups;
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

  int row = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
  if (row >= N)
    return;

  const float *x = inp + row * C;
  float *const y = out + row * C;

  SumMax sm_partial;
  sm_partial.maxval = -INFINITY;
  sm_partial.sum = 0.0f;

  for (int i = warp.thread_rank(); i < C; i += warp.size())
    sm_partial = reduce_sum_max_op(sm_partial, {x[i], 1.0f});

  SumMax sm_total = cg::reduce(warp, sm_partial, reduce_sum_max_op);

  for (int i = warp.thread_rank(); i < C; i += warp.size())
    y[i] = expf(x[i] - sm_total.maxval) / sm_total.sum;
}

extern "C" void launch_hecbench_master_softmax_online1_f32(
    float *out,
    const float *inp,
    int N,
    int C) {
  constexpr int block_size = 256;
  constexpr int warp_size = 32;
  dim3 grid((N * warp_size + block_size - 1) / block_size);
  dim3 block(block_size);
  softmax_forward_online_kernel<<<grid, block>>>(out, inp, N, C);
}
