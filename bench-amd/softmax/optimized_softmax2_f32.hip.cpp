#include <hip/hip_cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <hip/hip_runtime.h>
#include <math.h>

__global__ void softMax2(const int numSlice,
                         const int sliceSize,
                         const float *src,
                         float *dest) {
  namespace cg = cooperative_groups;
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  int i = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
  if (i >= numSlice)
    return;

  float max_ = src[i * sliceSize];
  for (int j = warp.thread_rank(); j < sliceSize; j += warp.size())
    max_ = max(max_, src[i * sliceSize + j]);
  max_ = cg::reduce(warp, max_, cg::greater<float>{});

  float sum = 0.0f;
  for (int j = warp.thread_rank(); j < sliceSize; j += warp.size())
    sum += expf(src[i * sliceSize + j] - max_);
  sum = cg::reduce(warp, sum, cg::plus<float>{});

  for (int j = warp.thread_rank(); j < sliceSize; j += warp.size())
    dest[i * sliceSize + j] = expf(src[i * sliceSize + j] - max_) / sum;
}

extern "C" void launch_hecbench_master_softmax_optimized_softmax2_f32(
    int numSlice,
    int sliceSize,
    const float *src,
    float *dest) {
  constexpr int block_size = 256;
  dim3 grids((numSlice + block_size / 32 - 1) / (block_size / 32));
  dim3 blocks(block_size);
  softMax2<<<grids, blocks>>>(numSlice, sliceSize, src, dest);
}
