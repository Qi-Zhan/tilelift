#include <hip/hip_runtime.h>

__global__ void conv1d_kernel(const float *__restrict__ in,
                              float *__restrict__ out,
                              const float *__restrict__ mask,
                              int input_width,
                              int mask_width) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  float s = 0.0f;
  int start = i - mask_width / 2;
  for (int j = 0; j < mask_width; ++j) {
    int idx = start + j;
    float term = 0.0f;
    if (idx >= 0 && idx < input_width)
      term = in[idx] * mask[j];
    s += term;
  }
  out[i] = s;
}

extern "C" void launch_hecbench_master_convolution1d_conv1d_f32(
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
  conv1d_kernel<<<grid, block>>>(in, out, mask, input_width, mask_width);
}
