#include <hip/hip_runtime.h>
#include <math.h>

template<typename opmath_t>
__device__ __inline__ opmath_t gelu(opmath_t x) {
  constexpr opmath_t kAlpha = M_SQRT1_2;
  return x * opmath_t(0.5) * (opmath_t(1) + erf(x * kAlpha));
}

template<typename scalar_t, typename opmath_t, int BLOCK_DIM_X, int DIM_LAST, int VEC_ELEMS, int FOR_LOOP>
__global__ void geglu_kernel(scalar_t *out, const scalar_t *x_and_gate)
{
  static_assert(DIM_LAST % (BLOCK_DIM_X * VEC_ELEMS) == 0, "cannot decide CHUNKS_PER_ROW");
  constexpr int CHUNKS_PER_ROW = DIM_LAST / (BLOCK_DIM_X * VEC_ELEMS);
  struct alignas(sizeof(scalar_t) * VEC_ELEMS) U {
    scalar_t data[VEC_ELEMS];
  };
  U ux[FOR_LOOP];
  U ugate[FOR_LOOP];
  U uout[FOR_LOOP];
  for (int k = 0; k < FOR_LOOP; k++) {
    int idxN = (blockIdx.x * FOR_LOOP + k) / CHUNKS_PER_ROW;
    int idxR = ((blockIdx.x * FOR_LOOP + k) % CHUNKS_PER_ROW * BLOCK_DIM_X + threadIdx.x) * VEC_ELEMS;
    ux[k]    = *reinterpret_cast<U const *>(&x_and_gate[(idxN * 2 + 0) * (int64_t)DIM_LAST + idxR]);
    ugate[k] = *reinterpret_cast<U const *>(&x_and_gate[(idxN * 2 + 1) * (int64_t)DIM_LAST + idxR]);
  }
  for (int k = 0; k < FOR_LOOP; k++) {
    for (int i = 0; i < VEC_ELEMS; i++) {
      opmath_t gelu_out = gelu(static_cast<opmath_t>(ugate[k].data[i]));
      uout[k].data[i] = static_cast<scalar_t>(static_cast<opmath_t>(ux[k].data[i]) * gelu_out);
    }
  }
  for (int k = 0; k < FOR_LOOP; k++) {
    int idxN = (blockIdx.x * FOR_LOOP + k) / CHUNKS_PER_ROW;
    int idxR = ((blockIdx.x * FOR_LOOP + k) % CHUNKS_PER_ROW * BLOCK_DIM_X + threadIdx.x) * VEC_ELEMS;
    *reinterpret_cast<U *>(&out[idxN * (int64_t)DIM_LAST + idxR]) = uout[k];
  }
}

extern "C" void launch_hecbench_master_geglu_vec_f32(
    float *out,
    const float *x_and_gate,
    int64_t n) {
  constexpr int BLOCK_DIM_X = 128;
  constexpr int DIM_LAST = 5120;
  constexpr int VEC_ELEMS = 8;
  constexpr int FOR_LOOP = 2;
  dim3 grid_dim(n * DIM_LAST / (BLOCK_DIM_X * VEC_ELEMS * FOR_LOOP));
  geglu_kernel<float, float, BLOCK_DIM_X, DIM_LAST, VEC_ELEMS, FOR_LOOP>
      <<<grid_dim, BLOCK_DIM_X>>>(out, x_and_gate);
}
