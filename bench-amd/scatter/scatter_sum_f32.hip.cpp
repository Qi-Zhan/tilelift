#include <hip/hip_runtime.h>
#include <stdint.h>
#include "TensorInfo.h"
#include "reducer.h"

#define THREADS 256
#define BLOCKS(N) ((N + THREADS - 1) / THREADS)

template <typename scalar_t, ReductionType REDUCE>
__global__ void scatter_kernel(const scalar_t *src_data,
                               const TensorInfo<int64_t, int64_t> index_info,
                               scalar_t *out_data,
                               int E,
                               int K,
                               int N,
                               int numel) {
  int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

  int b = thread_idx / (E * K);
  int k = thread_idx % K;

  if (thread_idx < numel) {
    int offset =
        IndexToOffset<int64_t, int64_t, -1>::get(thread_idx, index_info);
    int64_t idx = index_info.data[offset];

    Reducer<scalar_t, REDUCE>::atomic_write(
        out_data + b * N * K + idx * K + k, src_data[thread_idx]);
  }
}

extern "C" void launch_hecbench_master_scatter_sum_f32(
    const float *src_data,
    int64_t *index_data,
    float *out_data,
    int E,
    int K,
    int N,
    int numel) {
  int64_t tensor_sizes[] = {numel};
  int64_t tensor_strides[] = {1};
  TensorInfo<int64_t, int64_t> index_info(index_data, 1, tensor_sizes,
                                          tensor_strides);

  dim3 grids(BLOCKS(numel));
  dim3 blocks(THREADS);
  scatter_kernel<float, SUM><<<grids, blocks>>>(
      src_data, index_info, out_data, E, K, N, numel);
}
