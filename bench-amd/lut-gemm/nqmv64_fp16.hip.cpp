// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "nQWeight_fp16.h"
#include "mv_fp16.h"

extern "C" void launch_hecbench_master_lut_gemm_nqmv64_fp16(
    uint32_t *W,
    half *alpha,
    half *input,
    half *output,
    int M,
    int K,
    int NUM_BITS,
    int group_size) {
  constexpr int K_TILE_SIZE = 64;
  constexpr int M_TILE_SIZE = 2048;
  constexpr int NUM_THREADS = 256;
  dim3 grid(div_roundup(M, M_TILE_SIZE), div_roundup(K, K_TILE_SIZE));
  dim3 block(NUM_THREADS);
  _nqmv<K_TILE_SIZE><<<grid, block>>>(
      W, alpha, input, output, M, K, NUM_BITS, M_TILE_SIZE, group_size);
}
