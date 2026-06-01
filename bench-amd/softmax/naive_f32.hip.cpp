#include <hip/hip_runtime.h>
#include <math.h>

__global__
void softMax(const int numSlice, const int sliceSize,
             const float* src, float* dest)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numSlice) return;
  float max_ = src[i * sliceSize];
  for (int j = 0; j < sliceSize; j++) {
    max_ = max(max_, src[i * sliceSize + j]);
  }
  float sum = 0;
  for (int j = 0; j < sliceSize; j++) {
    sum += expf(src[i * sliceSize + j] - max_);
  }
  for (int j = 0; j < sliceSize; j++) {
    dest[i * sliceSize + j] = expf(src[i * sliceSize + j] - max_) / sum;
  }
}

extern "C" void launch_hecbench_master_softmax_naive_f32(
    int numSlice,
    int sliceSize,
    const float* src,
    float* dest) {
  constexpr int block_size = 256;
  dim3 grids((numSlice + block_size - 1) / block_size);
  dim3 blocks(block_size);
  softMax<<<grids, blocks>>>(numSlice, sliceSize, src, dest);
}
