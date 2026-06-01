#include <hip/hip_runtime.h>

#define CEILDIV(x, y) (((x) + (y) - 1) / (y))

template <typename scalar_t>
__device__ void _count_and_sort_expert_tokens(
    const scalar_t* __restrict__ topk_ids,
    int* __restrict__ sorted_token_ids, int* __restrict__ cumsum_buffer,
    int* __restrict__ expert_map, int numel, int num_experts,
    int max_num_tokens_padded, int* __restrict__ token_mask,
    int model_offset, int topk_num)
{
  const int tid = blockIdx.y * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.y;

  for (int i = tid; i < numel; i += stride) {
    int expert_id = topk_ids[i];
    if (expert_id >= num_experts) {
      continue;
    }

    if (expert_map != nullptr) {
      expert_id = expert_map[expert_id];
      if (expert_id == -1) continue;
    }

    if (token_mask == nullptr || token_mask[i / topk_num]) {
      int rank_post_pad = atomicAdd(&cumsum_buffer[(model_offset * (num_experts + 1)) + expert_id], 1);
      sorted_token_ids[max_num_tokens_padded * model_offset + rank_post_pad] = i;
    }
  }
}

template <typename scalar_t>
__global__ void count_and_sort_expert_tokens_kernel(
    const scalar_t* __restrict__ topk_ids,
    int* __restrict__ sorted_token_ids, int* __restrict__ cumsum_buffer,
    int* __restrict__ expert_map, int numel, int num_experts,
    int max_num_tokens_padded, int topk_num)
{
  _count_and_sort_expert_tokens(
      topk_ids, sorted_token_ids, cumsum_buffer, expert_map, numel, num_experts,
      max_num_tokens_padded, nullptr, 0, topk_num);
}

extern "C" void launch_hecbench_master_moe_align_count_sort(
    const int* topk_ids,
    int* sorted_token_ids,
    int* cumsum_buffer,
    int numel,
    int num_experts,
    int max_num_tokens_padded,
    int topk_num) {
  const int block_threads = 256;
  const int num_blocks = CEILDIV(numel, block_threads);
  const int max_blocks = 65535;
  const int actual_blocks = num_blocks < max_blocks ? num_blocks : max_blocks;
  dim3 gridDims(1, actual_blocks);
  count_and_sort_expert_tokens_kernel<int><<<gridDims, block_threads>>>(
      topk_ids,
      sorted_token_ids,
      cumsum_buffer,
      nullptr,
      numel,
      num_experts,
      max_num_tokens_padded,
      topk_num);
}
