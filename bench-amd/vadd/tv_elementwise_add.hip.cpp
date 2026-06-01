#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#include <assert.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

static constexpr int WARP_SIZE = 32;
static constexpr int TILE_M = 16;
static constexpr int TILE_N = 256;
static constexpr int VALS_M = 4;
static constexpr int VALS_N = 8;
static constexpr int WARPS = TILE_M / VALS_M;

__global__ void tv_elementwise_add_kernel(
    const __half* __restrict__ gA,
    const __half* __restrict__ gB,
    __half* __restrict__ gC,
    const int M,
    const int N) {
  int blk_row = blockIdx.y * TILE_M;
  int blk_col = blockIdx.x * TILE_N;
  int warp_id = threadIdx.x / WARP_SIZE;
  int lane_id = threadIdx.x % WARP_SIZE;
  int row_start = blk_row + warp_id * VALS_M;
  int col_start = blk_col + lane_id * VALS_N;

#pragma unroll
  for (int vm = 0; vm < VALS_M; ++vm) {
    int row = row_start + vm;
    size_t base = (size_t)row * N + col_start;
    __half a_frag[VALS_N];
    __half b_frag[VALS_N];
    __half c_frag[VALS_N];

    *reinterpret_cast<float4*>(a_frag) =
        *reinterpret_cast<const float4*>(gA + base);
    *reinterpret_cast<float4*>(b_frag) =
        *reinterpret_cast<const float4*>(gB + base);

    auto a = reinterpret_cast<const __half2*>(a_frag);
    auto b = reinterpret_cast<const __half2*>(b_frag);
    auto c = reinterpret_cast<__half2*>(c_frag);

#pragma unroll
    for (int i = 0; i < VALS_N / 2; i++)
      c[i] = __hadd2(a[i], b[i]);

    *reinterpret_cast<float4*>(gC + base) =
        *reinterpret_cast<const float4*>(c_frag);
  }
}

extern "C" void launch_hecbench_master_vadd_tv_elementwise_add(
    const __half* dA,
    const __half* dB,
    __half* dC,
    int M,
    int N) {
  assert(M % TILE_M == 0 && "M must be divisible by TILE_M=16");
  assert(N % TILE_N == 0 && "N must be divisible by TILE_N=256");
  dim3 grid(N / TILE_N, M / TILE_M);
  dim3 block(WARPS * WARP_SIZE);
  tv_elementwise_add_kernel<<<grid, block>>>(dA, dB, dC, M, N);
}
