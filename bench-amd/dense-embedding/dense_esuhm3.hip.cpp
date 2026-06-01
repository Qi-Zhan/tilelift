#include <hip/hip_runtime.h>

template <typename T>
__global__ void dense_esuhm3(
    const T* __restrict__ input,
    const T* __restrict__ dense,
          T* output,
    int embedding_dim,
    const int* __restrict__ offset)
{
  const int batch_idx = blockIdx.x;
  const int start = offset[batch_idx];
  const int range = offset[batch_idx + 1] - start;

  for (int s = 0; s < range; s += blockDim.x) {
    int idx = s + threadIdx.x;
    if (idx < range) {
      T input_elem = input[start + idx];
      T dense_elem = dense[batch_idx * embedding_dim + idx % embedding_dim];
      output[start + idx] = input_elem + dense_elem;
    }
  }
}

extern "C" void launch_hecbench_master_dense_embedding_esuhm3_f32(
    const float* input,
    const float* dense,
    float* output,
    int embedding_dim,
    const int* offset,
    int batch_size) {
  constexpr int block_size = 256;
  dense_esuhm3<float><<<batch_size, block_size>>>(
      input, dense, output, embedding_dim, offset);
}
