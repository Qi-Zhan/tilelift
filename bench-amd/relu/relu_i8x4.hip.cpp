// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>

__global__
void Relu_impl1(int count, const int* input, int* output)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    uint4 v;
    char4 b;
    b.x = input[index] & 0xFF;
    b.y = (input[index] >> 8) & 0xFF;
    b.z = (input[index] >> 16) & 0xFF;
    b.w = (input[index] >> 24) & 0xFF;
    v.x = max(b.x, 0);
    v.y = max(b.y, 0);
    v.z = max(b.z, 0);
    v.w = max(b.w, 0);
    output[index] = v.w << 24 | v.z << 16 | v.y << 8 | v.x;
  }
}

extern "C" void launch_hecbench_master_relu_i8x4(
    int count,
    const int* input,
    int* output) {
  constexpr int block_size = 256;
  int grid = (count + block_size - 1) / block_size;
  Relu_impl1<<<grid, block_size>>>(count, input, output);
}
