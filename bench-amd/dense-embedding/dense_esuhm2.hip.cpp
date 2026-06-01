#include <hip/hip_runtime.h>

template <typename T>
__global__ void dense_esuhm2(
    const T* __restrict__ input,
    const T* __restrict__ dense,
          T* output,
    int embedding_dim,
    const int* __restrict__ offset)
{
  const int batch_idx  = blockIdx.x;
  const int start = offset[batch_idx];
  const int range = offset[batch_idx + 1] - start;
  for (int idx = threadIdx.x; idx < embedding_dim; idx += blockDim.x) {
    const T dense_elem = dense[batch_idx * embedding_dim + idx];
    for (int nested_idx = idx; nested_idx < range; nested_idx += embedding_dim) {
      output[start + nested_idx] = input[start + nested_idx] + dense_elem;
    }
  }
}

extern "C" void launch_hecbench_master_dense_embedding_esuhm2_f32(
    const float* input,
    const float* dense,
    float* output,
    int embedding_dim,
    const int* offset,
    int batch_size) {
  constexpr int block_size = 256;
  dense_esuhm2<float><<<batch_size, block_size>>>(
      input, dense, output, embedding_dim, offset);
}
