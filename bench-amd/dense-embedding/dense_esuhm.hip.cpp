#include <hip/hip_runtime.h>

template <typename T>
__global__ void dense_esuhm(
    const T* __restrict__ input,
    const T* __restrict__ dense,
          T* output,
    int embedding_dim,
    const int* __restrict__ offset)
{
  const int batch_idx  = blockIdx.x;
  const int grain_size = blockDim.x;
  const int tid = threadIdx.x;
  const int range = offset[batch_idx + 1] - offset[batch_idx];
  for (int idx = tid; idx < embedding_dim; idx += grain_size) {
    const T dense_elem = dense[batch_idx * embedding_dim + idx];
    for (int nested_idx = idx; nested_idx < range; nested_idx += embedding_dim) {
      output[offset[batch_idx] + nested_idx] = input[offset[batch_idx] + nested_idx] + dense_elem;
    }
  }
}

extern "C" void launch_hecbench_master_dense_embedding_esuhm_f32(
    const float* input,
    const float* dense,
    float* output,
    int embedding_dim,
    const int* offset,
    int batch_size) {
  constexpr int block_size = 256;
  dense_esuhm<float><<<batch_size, block_size>>>(
      input, dense, output, embedding_dim, offset);
}
