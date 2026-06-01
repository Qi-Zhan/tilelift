#include <hip/hip_runtime.h>

__global__ void ScanLargeArrays(float *__restrict__ output,
                                const float *__restrict__ input,
                                const unsigned int block_size,
                                float *__restrict__ sumBuffer) {
  extern __shared__ float block[];
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int gid = bid * blockDim.x + tid;

  block[2 * tid] = input[2 * gid];
  block[2 * tid + 1] = input[2 * gid + 1];
  __syncthreads();

  float cache0 = block[0];
  float cache1 = cache0 + block[1];

  for (int stride = 1; stride < block_size; stride *= 2) {
    if (2 * tid >= stride) {
      cache0 = block[2 * tid - stride] + block[2 * tid];
      cache1 = block[2 * tid + 1 - stride] + block[2 * tid + 1];
    }
    __syncthreads();

    block[2 * tid] = cache0;
    block[2 * tid + 1] = cache1;

    __syncthreads();
  }

  sumBuffer[bid] = block[block_size - 1];

  if (tid == 0) {
    output[2 * gid] = 0.0f;
    output[2 * gid + 1] = block[2 * tid];
  } else {
    output[2 * gid] = block[2 * tid - 1];
    output[2 * gid + 1] = block[2 * tid];
  }
}

extern "C" void launch_hecbench_master_scan2_scan_large_arrays_f32(
    float *output,
    const float *input,
    unsigned int length,
    unsigned int block_size,
    float *sumBuffer) {
  dim3 grid(length / block_size);
  dim3 block(block_size / 2);
  ScanLargeArrays<<<grid, block, sizeof(float) * block_size>>>(
      output, input, block_size, sumBuffer);
}
