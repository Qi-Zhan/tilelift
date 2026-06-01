#include <hip/hip_runtime.h>

__global__ void blockAddition(const float *__restrict__ input,
                              float *__restrict__ output) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int gid = bid * blockDim.x + tid;

  __shared__ float value;
  if (tid == 0)
    value = input[bid];
  __syncthreads();

  output[gid] += value;
}

extern "C" void launch_hecbench_master_scan2_block_addition_f32(
    const float *input,
    float *output,
    unsigned int length,
    unsigned int block_size) {
  constexpr unsigned int kBlockSize = 256;
  (void)block_size;
  dim3 grid(length / kBlockSize);
  dim3 block(kBlockSize);
  blockAddition<<<grid, block>>>(input, output);
}
