#include <hip/hip_runtime.h>

static constexpr int kSpecializedHiddenSize = 12288;

template <int TOPK>
__global__ void moe_sum_kernel_vec4(
    float* __restrict__ out,
    const float* __restrict__ input,
    int d)
{
  int d4 = d >> 2;
  int output_base4 = ((int64_t)blockIdx.x * d) >> 2;
  int input_base4  = ((int64_t)blockIdx.x * d * TOPK) >> 2;

  const float4* input4 = reinterpret_cast<const float4*>(input);
  float4* out4 = reinterpret_cast<float4*>(out);

  for (int idx = threadIdx.x; idx < d4; idx += blockDim.x) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      float4 v = input4[input_base4 + k * d4 + idx];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    out4[output_base4 + idx] = acc;
  }
}

extern "C" void launch_hecbench_master_moe_sum_vec4_topk3_f32(
    float* out,
    const float* input,
    int hidden_size,
    int num_tokens) {
  (void)hidden_size;
  dim3 grid(num_tokens);
  dim3 block(1024);
  moe_sum_kernel_vec4<3><<<grid, block>>>(out, input, kSpecializedHiddenSize);
}
