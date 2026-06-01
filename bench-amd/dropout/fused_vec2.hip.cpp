#include <hip/hip_runtime.h>
#include <hiprand/hiprand_kernel.h>
#include <utility>

template<typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vector {
  scalar_t val[vec_size];
};

template <typename scalar_t,
          typename accscalar_t,
          typename IndexType,
          typename mask_t,
          int VEC>
__global__ void
fused_dropout_kernel_vec(
  const scalar_t *__restrict__ a,
        scalar_t *__restrict__ b,
         mask_t *__restrict__ c,
  IndexType totalElements,
  accscalar_t p,
  std::pair<uint64_t, uint64_t> seeds)
{
  using LoadT = aligned_vector<scalar_t, VEC>;
  using MaskLoadT = aligned_vector<mask_t, VEC>;

  bool gridxvec_loop_state = 0;

  accscalar_t scale = accscalar_t(1)/p;
  IndexType idx = blockIdx.x * blockDim.x + threadIdx.x;

  hiprandStatePhilox4_32_10_t state;
  hiprand_init(seeds.first, idx, seeds.second, &state);

  for (IndexType linearIndex = idx * VEC;
       linearIndex < totalElements;
       linearIndex += gridDim.x * blockDim.x * VEC) {

    scalar_t src[VEC];
    LoadT *value = reinterpret_cast<LoadT*>(&src);

    float4 rand;
    if ((VEC == 4) || (gridxvec_loop_state == 0)) {
      rand = hiprand_uniform4(&state);
    } else {
      rand.x = rand.z;
      rand.y = rand.w;
      gridxvec_loop_state = !gridxvec_loop_state;
    }
    rand.x = rand.x < p;
    rand.y = rand.y < p;
    if (VEC == 4) {
      rand.z = rand.z < p;
      rand.w = rand.w < p;
    }

    *value = *reinterpret_cast<const LoadT*>(&a[linearIndex]);

    scalar_t r[VEC];
    mask_t mask[VEC];

#pragma unroll
    for (int ii = 0; ii < VEC; ii++) {
      r[ii] = src[ii]*(&rand.x)[ii]*scale;
      mask[ii] = (mask_t)(&rand.x)[ii];
    }
    *(reinterpret_cast<LoadT*>(&b[linearIndex])) = *reinterpret_cast<LoadT*>(&r[0]);
    *(reinterpret_cast<MaskLoadT*>(&c[linearIndex])) = *reinterpret_cast<MaskLoadT*>(&mask[0]);

    __syncthreads();
  }
}

extern "C" void launch_hecbench_master_dropout_fused_vec2_f32(
    const float *a,
    float *b,
    uint8_t *mask,
    unsigned int total_elements,
    float p,
    uint64_t seed,
    uint64_t offset) {
  dim3 dim_block(256);
  dim3 grid_vec2(512 / 2);
  std::pair<uint64_t, uint64_t> rng_engine_inputs;
  rng_engine_inputs.first = seed;
  rng_engine_inputs.second = offset;
  fused_dropout_kernel_vec<float, float, unsigned int, uint8_t, 2>
      <<<grid_vec2, dim_block>>>(a, b, mask, total_elements, p, rng_engine_inputs);
}
