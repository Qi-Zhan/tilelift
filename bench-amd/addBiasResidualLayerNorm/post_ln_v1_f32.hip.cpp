// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include "kernels.h"

extern "C" void launch_hecbench_master_add_bias_residual_layernorm_v1_f32(
    float *out,
    const float *input,
    const float *bias,
    const float *gamma,
    const float *beta,
    int m,
    int n) {
  dim3 grid(m);
  dim3 block(n < 256 ? n : 256);
  addBiasResidualPostLayerNorm<float, 1>
      <<<grid, block>>>(out, input, bias, gamma, beta, 1e-6f, n);
}
