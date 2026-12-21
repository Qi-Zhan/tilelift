// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>

__device__ __forceinline__ int relu_i8_lane(int input, int shift) {
  int lane = (input >> shift) & 0xFF;
  int signed_lane = lane >= 128 ? lane - 256 : lane;
  int clamped = signed_lane > 0 ? signed_lane : 0;
  return (clamped & 0xFF) << shift;
}

__device__ __forceinline__ int vmaxs4_relu_zero(int input) {
  // cgeist currently recovers __vmaxs4 as undef; spell the same signed-byte
  // max with scalar integer ops so the kernel semantics are visible.
  return relu_i8_lane(input, 0) | relu_i8_lane(input, 8) |
         relu_i8_lane(input, 16) | relu_i8_lane(input, 24);
}

__global__
void Relu_impl2(int count, const int* input, int* output)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] = vmaxs4_relu_zero(input[index]);
  }
}

extern "C" void launch_hecbench_master_relu_vmaxs4(
    int count,
    const int* input,
    int* output) {
  constexpr int block_size = 256;
  int grid = (count + block_size - 1) / block_size;
  Relu_impl2<<<grid, block_size>>>(count, input, output);
}
