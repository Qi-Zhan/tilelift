#include <hip/hip_runtime.h>

#define GROUP_SIZE 256

struct AppleTree
{
  int apples[4096];
};

template <int treeSize>
__global__
void AoSKernel(const AppleTree *__restrict__ trees,
               int *__restrict__ outBuf)
{
  uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  uint res = 0;
  for(int i = 0; i < treeSize; i++)
  {
    res += trees[gid].apples[i];
  }
  outBuf[gid] = res;
}

extern "C" void launch_hecbench_master_layout_aos_i32(
    const int *input,
    int *output,
    int tree_num,
    int tree_size,
    int repeat) {
  (void)repeat;
  (void)tree_size;
  dim3 grid(tree_num / GROUP_SIZE);
  dim3 block(GROUP_SIZE);
  AoSKernel<4096><<<grid, block>>>((const AppleTree*)input, output);
}
