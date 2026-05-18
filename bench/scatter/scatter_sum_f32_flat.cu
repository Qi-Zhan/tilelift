#include <cuda.h>
#include <stdint.h>

#define THREADS 256
#define BLOCKS(N) ((N + THREADS - 1) / THREADS)

__global__ void scatter_sum_flat_kernel(
    const float* src_data,
    const int64_t* index_data,
    float* out_data,
    int E,
    int K,
    int N,
    int numel)
{
  int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int b = thread_idx / (E * K);
  int k = thread_idx % K;

  if (thread_idx < numel) {
    int64_t idx = index_data[thread_idx];
    atomicAdd(out_data + b * N * K + idx * K + k, src_data[thread_idx]);
  }
}

extern "C" void launch_hecbench_master_scatter_sum_f32_flat(
    const float* src_data,
    int64_t* index_data,
    float* out_data,
    int E,
    int K,
    int N,
    int numel)
{
  dim3 grids(BLOCKS(numel));
  dim3 blocks(THREADS);
  scatter_sum_flat_kernel<<<grids, blocks>>>(
      src_data, index_data, out_data, E, K, N, numel);
}
