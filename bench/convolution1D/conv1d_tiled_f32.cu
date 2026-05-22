#include <cuda_runtime.h>

__global__ void conv1d_tiled_kernel(const float *__restrict__ in,
                                    float *__restrict__ out,
                                    const float *__restrict__ mask,
                                    int input_width,
                                    int mask_width) {
  extern __shared__ unsigned char smem[];
  float *tile = reinterpret_cast<float *>(smem);
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  int n = mask_width / 2;

  int halo_left = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
  if (threadIdx.x >= blockDim.x - n)
    tile[threadIdx.x - (blockDim.x - n)] = halo_left < 0 ? 0.0f : in[halo_left];

  tile[n + threadIdx.x] = in[blockIdx.x * blockDim.x + threadIdx.x];

  int halo_right = (blockIdx.x + 1) * blockDim.x + threadIdx.x;
  if (threadIdx.x < n)
    tile[threadIdx.x + blockDim.x + n] =
        halo_right >= input_width ? 0.0f : in[halo_right];

  __syncthreads();

  float s = 0.0f;
  for (int j = 0; j < mask_width; ++j)
    s += tile[threadIdx.x + j] * mask[j];

  out[i] = s;
}

extern "C" void launch_hecbench_master_convolution1d_conv1d_tiled_f32(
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
  size_t smem_bytes = sizeof(float) * (kBlockSize + mask_width - 1);
  conv1d_tiled_kernel<<<grid, block, smem_bytes>>>(
      in, out, mask, input_width, mask_width);
}
