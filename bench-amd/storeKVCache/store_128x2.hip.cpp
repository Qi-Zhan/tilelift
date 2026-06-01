#include <hip/hip_runtime.h>
#include <stdint.h>

#define WARP_SIZE 32

template <typename T>
__global__ void store_kv_cache_128x2(
    uint64_t* __restrict__ k_cache,
    uint64_t* __restrict__ v_cache,
    const T* __restrict__ out_loc,
    const uint64_t batch_size,
    const uint64_t* __restrict__ k,
    const uint64_t* __restrict__ v,
    const uint64_t kv_cache_stride,
    const uint64_t kv_input_stride,
    const uint64_t num_items)
{
  const auto idx = blockIdx.x * blockDim.x + threadIdx.x;
  const auto warp_id = idx / WARP_SIZE;
  const auto lane_id = idx % WARP_SIZE;
  if (warp_id >= batch_size) return;
  const auto offset = out_loc[warp_id];

  const auto copy_k = lane_id < WARP_SIZE / 2;
  const auto copy_id = lane_id % (WARP_SIZE / 2);
  const auto cache = copy_k ? k_cache : v_cache;
  const auto input = copy_k ? k : v;
  const auto dst = cache + offset * kv_cache_stride;
  const auto src = input + warp_id * kv_input_stride;
  for (uint64_t i = 0; i < num_items; ++i) {
    dst[copy_id + i * (WARP_SIZE / 2)] =
        src[copy_id + i * (WARP_SIZE / 2)];
  }
}

extern "C" void launch_hecbench_master_store_kv_cache_128x2_u64_i32(
    uint64_t* k_cache,
    uint64_t* v_cache,
    const int32_t* out_loc,
    uint64_t batch_size,
    const uint64_t* k,
    const uint64_t* v,
    uint64_t kv_cache_stride,
    uint64_t kv_input_stride,
    uint64_t num_items) {
  constexpr int num_threads = 256;
  constexpr int num_warps = num_threads / WARP_SIZE;
  int num_blocks = (batch_size + num_warps - 1) / num_warps;
  store_kv_cache_128x2<int32_t><<<num_blocks, num_threads>>>(
      k_cache,
      v_cache,
      out_loc,
      batch_size,
      k,
      v,
      kv_cache_stride,
      kv_input_stride,
      num_items);
}
