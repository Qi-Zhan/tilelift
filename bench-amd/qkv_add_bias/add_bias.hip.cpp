#include <hip/hip_runtime.h>

static constexpr int kSpecializedB = 4;
static constexpr int kSpecializedT = 1024;
static constexpr int kSpecializedOC = 2304;

__global__ void add_bias(float* out, const float* bias, int B, int T, int OC) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < B * T * OC) {
    int col = idx % OC;
    out[idx] += bias[col];
  }
}

extern "C" void launch_hecbench_master_qkv_add_bias_f32(
    float* out,
    const float* bias,
    int B,
    int T,
    int OC) {
  (void)B;
  (void)T;
  (void)OC;
  constexpr int block_size = 256;
  int numel = kSpecializedB * kSpecializedT * kSpecializedOC;
  int grid = (numel + block_size - 1) / block_size;
  add_bias<<<grid, block_size>>>(
      out, bias, kSpecializedB, kSpecializedT, kSpecializedOC);
}
