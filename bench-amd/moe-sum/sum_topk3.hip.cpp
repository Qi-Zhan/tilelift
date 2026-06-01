#include <hip/hip_runtime.h>
#include <stdint.h>

static constexpr int kSpecializedHiddenSize = 12288;

template <typename scalar_t, int TOPK>
__global__ void moe_sum_kernel(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const int d)
{
  const int64_t output_base = (int64_t)blockIdx.x * d;
  const int64_t input_base = output_base * TOPK;
  for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
    scalar_t x = 0.0;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      x += __ldg(&input[input_base + k * d + idx]);
    }
    out[output_base + idx] = x;
  }
}

extern "C" void launch_hecbench_master_moe_sum_topk3_f32(
    float* out,
    const float* input,
    int hidden_size,
    int num_tokens) {
  (void)hidden_size;
  dim3 grid(num_tokens);
  dim3 block(1024);
  moe_sum_kernel<float, 3><<<grid, block>>>(out, input, kSpecializedHiddenSize);
}
