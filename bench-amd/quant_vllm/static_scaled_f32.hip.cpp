// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "utils.h"

template <typename scalar_t, typename scale_type>
__global__ void static_scaled_int8_quant_kernel(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type const scale, const int hidden_size) {
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.x;

  out += token_idx * hidden_size;
  input += token_idx * hidden_size;

  for (int i = tid; i < hidden_size; i += blockDim.x) {
    out[i] = float_to_int8_rn(static_cast<float>(input[i]) / scale);
  }
}

extern "C" void launch_hecbench_master_quant_vllm_static_scaled_f32(
    const float *input,
    int8_t *out,
    int hidden_size,
    int num_tokens,
    float scale) {
  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  static_scaled_int8_quant_kernel<float, float>
      <<<grid, block>>>(input, out, scale, hidden_size);
}
