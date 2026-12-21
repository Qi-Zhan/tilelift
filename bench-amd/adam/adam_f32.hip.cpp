// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stddef.h>

typedef enum {
  ADAM_MODE_0 = 0,
  ADAM_MODE_1 = 1
} adamMode_t;

template <typename T, typename G>
__global__ void adam(
    T* __restrict__ p,
    T* __restrict__ m,
    T* __restrict__ v,
    const G* __restrict__ g,
    const float b1,
    const float b2,
    const float eps,
    const float grad_scale,
    const float step_size,
    const int time_step,
    const size_t vector_size,
    adamMode_t mode,
    const float decay) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < vector_size) {
    const size_t j = i;
    for (int t = 1; t <= time_step; t++) {
      T scaled_grad = g[j] / grad_scale;
      m[j] = b1 * m[j] + (1.f - b1) * scaled_grad;
      v[j] = b2 * v[j] + (1.f - b2) * scaled_grad * scaled_grad;
      float m_corrected = m[j] / (1.f - powf(b1, t));
      float v_corrected = v[j] / (1.f - powf(b2, t));
      float denom;
      if (mode == ADAM_MODE_0)
        denom = sqrtf(v_corrected + eps);
      else
        denom = sqrtf(v_corrected) + eps;
      float update = (m_corrected / denom) + (decay * p[j]);
      p[j] -= (step_size * update);
    }
  }
}

extern "C" void launch_hecbench_master_adam_f32(
    float* p,
    float* m,
    float* v,
    const float* g,
    int vector_size,
    int time_step) {
  constexpr int threads_per_block = 256;
  dim3 grids((vector_size + threads_per_block - 1) / threads_per_block);
  dim3 blocks(threads_per_block);
  adam<float, float><<<grids, blocks>>>(
      p,
      m,
      v,
      g,
      0.9f,
      0.999f,
      1e-8f,
      256.f,
      1e-3f,
      time_step,
      static_cast<size_t>(vector_size),
      ADAM_MODE_0,
      0.5f);
}
