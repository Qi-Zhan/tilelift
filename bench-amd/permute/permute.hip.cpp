#include <hip/hip_runtime.h>

__global__ void permute_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    float* __restrict__ V,
    const float* inp,
    int B, int T, int NH, int d) {
  // okay so now, this kernel wants Q,K,V to all be of shape (B, NH, T, d)
  // but instead, we have a single tensor QKV (inp) of shape (B, T, 3, NH, d)
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // Q[b][nh_][n][d_] = inp[b][n][0][nh_][d_]
  int C = NH * d;

  if (idx < B * C * T) {
    int b = idx / (C * T);
    int rest = idx % (C * T);
    int nh_ = rest / (T * d);
    rest = rest % (T * d);
    int n = rest / d;
    int d_ = rest % d;

    int inp_idx = \
            (b * T * 3 * C)
            +   (n * 3 * C)
            +       (0 * C)
            +          (nh_ * d)
            +                d_;

    Q[idx] = inp[inp_idx];
    K[idx] = inp[inp_idx + C];
    V[idx] = inp[inp_idx + 2 * C];
  }
}

extern "C" void launch_hecbench_master_permute_qkv_f32(
    float* out,
    const float* inp,
    int B,
    int T,
    int C,
    int NH) {
  constexpr int block_size = 256;
  int HS = C / NH;
  float *Q = out + 0 * B * T * C;
  float *K = out + 1 * B * T * C;
  float *V = out + 2 * B * T * C;
  int total_threads = B * T * C;
  int num_blocks = (total_threads + block_size - 1) / block_size;
  permute_kernel<<<num_blocks, block_size>>>(Q, K, V, inp, B, T, NH, HS);
}
