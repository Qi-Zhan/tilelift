// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.

#include <hip/hip_runtime.h>
#include "attention_kernels.cuh"

extern "C" void launch_hecbench_master_attention_paged_v1_f32_h128(
    float *out,
    const float *query,
    const float *key_cache,
    const float *value_cache,
    int num_kv_heads,
    float scale,
    const int *block_tables,
    const int *seq_lens,
    float *alibi_slopes,
    int num_seqs,
    int num_heads,
    int max_seq_len,
    int max_num_blocks_per_seq,
    int q_stride,
    int kv_block_stride,
    int kv_head_stride) {
  constexpr int head_size = 128;
  constexpr int block_size = 16;
  constexpr int num_threads = 128;
  constexpr bool is_block_sparse = false;
  constexpr int num_warps = num_threads / WARP_SIZE;

  int padded_max_seq_len =
      (max_seq_len + block_size - 1) / block_size * block_size;
  int logits_size = padded_max_seq_len * static_cast<int>(sizeof(float));
  int outputs_size =
      (num_warps / 2) * head_size * static_cast<int>(sizeof(float));
  int shared_mem_size = logits_size > outputs_size ? logits_size : outputs_size;

  dim3 grid(num_heads, num_seqs, 1);
  dim3 block(num_threads);
  paged_attention_v1_kernel<float, float, head_size, block_size, num_threads,
                            is_block_sparse>
      <<<grid, block, shared_mem_size, 0>>>(
          out, query, key_cache, value_cache, num_kv_heads, scale,
          block_tables, seq_lens, max_num_blocks_per_seq, alibi_slopes,
          q_stride, kv_block_stride, kv_head_stride, 0, 0, 0, 0, 0);
}
