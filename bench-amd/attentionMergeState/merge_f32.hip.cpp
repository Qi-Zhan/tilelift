#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

template <typename scalar_t>
inline __device__ float to_float(scalar_t u) {
  return u;
}

template <typename scalar_t>
inline __device__ void from_float(scalar_t& d, float s) {
  d = s;
}

template <typename scalar_t, const uint32_t NUM_THREADS>
__global__ void merge_attn_states_kernel(
          scalar_t* __restrict__ output,
    const scalar_t* __restrict__ prefix_output,
    const scalar_t* __restrict__ suffix_output,

          float* __restrict__ lse,
    const float* __restrict__ prefix_lse,
    const float* __restrict__ suffix_lse,

    const uint32_t num_tokens,
    const uint32_t num_heads,
    const uint32_t head_size)
{
  using pack_128b_t = uint4;
  const uint32_t pack_size = 16 / sizeof(scalar_t);
  const uint32_t threads_per_head = head_size / pack_size;

  const uint32_t global_idx = blockIdx.x * NUM_THREADS + threadIdx.x;
  const uint32_t token_head_threads = num_tokens * num_heads * threads_per_head;

  if (global_idx >= token_head_threads) return;

  const uint32_t token_head_idx = global_idx / threads_per_head;
  const uint32_t pack_idx = global_idx % threads_per_head;

  const uint32_t token_idx = token_head_idx / num_heads;
  const uint32_t head_idx = token_head_idx % num_heads;

  const uint32_t pack_offset = pack_idx * pack_size;

  const uint32_t head_offset =
      token_idx * num_heads * head_size + head_idx * head_size;
  const scalar_t* prefix_head_ptr = prefix_output + head_offset;
  const scalar_t* suffix_head_ptr = suffix_output + head_offset;
        scalar_t* output_head_ptr = output + head_offset;

  const uint32_t lse_offset = token_idx * num_heads + head_idx;
  float p_lse = prefix_lse[lse_offset];
  float s_lse = suffix_lse[lse_offset];
  const float neg_inf = __uint_as_float(0xff800000u);
  p_lse = isinf(p_lse) ? neg_inf : p_lse;
  s_lse = isinf(s_lse) ? neg_inf : s_lse;

  const float max_lse = fmaxf(p_lse, s_lse);
  p_lse = p_lse - max_lse;
  s_lse = s_lse - max_lse;
  const float p_se = expf(p_lse);
  const float s_se = expf(s_lse);
  const float out_se = p_se + s_se;
  const float p_scale = p_se / out_se;
  const float s_scale = s_se / out_se;

  if (pack_offset < head_size) {
    #pragma unroll
    for (uint32_t i = 0; i < pack_size; ++i) {
      const uint32_t offset = pack_offset + i;
      const float p_out_f = to_float(prefix_head_ptr[offset]);
      const float s_out_f = to_float(suffix_head_ptr[offset]);
      const float o_out_f = p_out_f * p_scale + (s_out_f * s_scale);
      from_float(output_head_ptr[offset], o_out_f);
    }
  }
  if (pack_idx == 0) {
    float out_lse = logf(out_se) + max_lse;
    lse[lse_offset] = out_lse;
  }
}

extern "C" void launch_hecbench_master_attention_merge_f32(
    float* output,
    const float* prefix_output,
    const float* suffix_output,
    float* lse,
    const float* prefix_lse,
    const float* suffix_lse,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_size) {
  constexpr uint32_t num_threads = 128;
  const uint32_t pack_size = 16 / sizeof(float);
  const uint32_t threads_per_head = head_size / pack_size;
  const uint32_t total_threads = num_tokens * num_heads * threads_per_head;
  dim3 block(num_threads);
  dim3 grid((total_threads + num_threads - 1) / num_threads);
  merge_attn_states_kernel<float, num_threads><<<grid, block>>>(
      output,
      prefix_output,
      suffix_output,
      lse,
      prefix_lse,
      suffix_lse,
      num_tokens,
      num_heads,
      head_size);
}
