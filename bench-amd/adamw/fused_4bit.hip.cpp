#include <hip/hip_runtime.h>
#include "kernels.h"

extern "C" void launch_hecbench_master_adamw_fused_4bit_f32(
    float *p,
    const float *g,
    float *m_qscale,
    float *v_qscale,
    int8_t *m,
    int8_t *v,
    int64_t vector_size,
    int step) {
  constexpr int threadsPerBlock = 64;
  int blocksPerGrid = (vector_size + threadsPerBlock - 1) / threadsPerBlock;
  dim3 grids(blocksPerGrid);
  dim3 blocks(threadsPerBlock);

  const float lr = 1e-3f;
  const float weight_decay = 1e-2f;
  const float beta1 = 0.9f;
  const float beta2 = 0.999f;
  const float eps = 1e-8f;
  const float resid_beta1 = 1.0f - beta1;
  const float resid_beta2 = 1.0f - beta2;
  const float weight_decay_update = 1.0f - lr * weight_decay;
  const float correction1 = 1.0f - powf(beta1, step);
  const float correction2_sqrt = sqrtf(1.0f - powf(beta2, step));
  const float step_size = lr / correction1;

  fused_4bit_kernel<float, threadsPerBlock><<<grids, blocks>>>(
      p,
      g,
      m_qscale,
      v_qscale,
      m,
      v,
      beta1,
      beta2,
      lr,
      weight_decay,
      eps,
      step,
      vector_size,
      correction1,
      correction2_sqrt,
      step_size,
      weight_decay_update,
      resid_beta1,
      resid_beta2);
}
