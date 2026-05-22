#include <cuda_runtime.h>

__global__ void conv1d_tiled_caching_kernel(const float *__restrict__ in,
                                            float *__restrict__ out,
                                            const float *__restrict__ mask,
                                            int input_width,
                                            int mask_width) {
  extern __shared__ unsigned char smem[];
  float *tile = reinterpret_cast<float *>(smem);

  int i = threadIdx.x + blockIdx.x * blockDim.x;
  tile[threadIdx.x] = in[i];
  __syncthreads();

  int this_tile_start = blockIdx.x * blockDim.x;
  int next_tile_start = (blockIdx.x + 1) * blockDim.x;
  int start = i - (mask_width / 2);
  float s = 0.0f;
  for (int j = 0; j < mask_width; ++j) {
    int in_index = start + j;
    if (in_index >= 0 && in_index < input_width) {
      if (in_index >= this_tile_start && in_index < next_tile_start)
        s += tile[threadIdx.x + j - (mask_width / 2)] * mask[j];
      else
        s += in[in_index] * mask[j];
    }
  }
  out[i] = s;
}

extern "C" void launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(
    const float *in,
    float *out,
    const float *mask,
    int input_width,
    int mask_width,
    int block_size) {
  constexpr int kBlockSize = 1024;
  (void)block_size;
  dim3 grid(input_width / kBlockSize);
  dim3 block(kBlockSize);
  size_t smem_bytes = sizeof(float) * kBlockSize;
  conv1d_tiled_caching_kernel<<<grid, block, smem_bytes>>>(
      in, out, mask, input_width, mask_width);
}
