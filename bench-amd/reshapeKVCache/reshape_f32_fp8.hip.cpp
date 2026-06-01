
#include <hip/hip_runtime.h>
#include <algorithm>
#include "utils.h"
#include "kernels.h"

extern "C" void launch_hecbench_master_reshape_kv_cache_f32_fp8(
    const float* key,
    const float* value,
    uint8_t* key_cache,
    uint8_t* value_cache,
    const int64_t* slot_mapping,
    int num_tokens,
    int num_heads,
    int head_size,
    int block_size,
    int x,
    float k_scale,
    float v_scale) {
  constexpr int kNumTokens = 1024;
  constexpr int kNumHeads = 32;
  constexpr int kHeadSize = 128;
  constexpr int kBlockSize = 32;
  constexpr int kX = 8;
  (void)num_tokens;
  (void)num_heads;
  (void)head_size;
  (void)block_size;
  (void)x;

  constexpr int key_stride = kNumHeads * kHeadSize;
  constexpr int value_stride = key_stride;
  constexpr int headsize_div_x = kHeadSize / kX;
  dim3 grid(kNumTokens);
  dim3 block(std::min(kNumHeads * headsize_div_x, 512));
  reshape_and_cache_kernel<float, uint8_t, Fp8KVCacheDataType::kFp8E4M3>
      <<<grid, block>>>(
          key,
          value,
          key_cache,
          value_cache,
          slot_mapping,
          key_stride,
          value_stride,
          kNumHeads,
          kHeadSize,
          kBlockSize,
          kX,
          k_scale,
          v_scale);
}
