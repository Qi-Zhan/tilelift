#include <hip/hip_runtime.h>
#include <hiprand/hiprand_kernel.h>
#include <utility>

const int UNROLL = 4;

template <typename scalar_t,
          typename accscalar_t,
          typename IndexType,
          typename mask_t>
__global__ void
fused_dropout_kernel(
  const scalar_t *__restrict__ a,
        scalar_t *__restrict__ b,
         mask_t *__restrict__ c,
  IndexType totalElements,
  accscalar_t p,
  std::pair<uint64_t, uint64_t> seeds)
{
  accscalar_t scale = accscalar_t(1)/p;
  IndexType idx = blockIdx.x * blockDim.x + threadIdx.x;

  hiprandStatePhilox4_32_10_t state;
  hiprand_init(seeds.first, idx, seeds.second, &state);

  IndexType rounded_size = ((totalElements - 1)/(blockDim.x * gridDim.x * UNROLL)+1) *
                           blockDim.x * gridDim.x * UNROLL;

  for (IndexType linearIndex = idx;
       linearIndex < rounded_size;
       linearIndex += gridDim.x * blockDim.x * UNROLL) {

    float4 rand = hiprand_uniform4(&state);
    scalar_t src[UNROLL];
    rand.x = rand.x < p;
    rand.y = rand.y < p;
    rand.z = rand.z < p;
    rand.w = rand.w < p;

    #pragma unroll
    for (int ii = 0; ii < UNROLL; ii++) {
      IndexType li = linearIndex + blockDim.x * gridDim.x * ii;
      if (li < totalElements) {
        const IndexType aOffset = li;
        src[ii] = a[aOffset];
      }
    }

    #pragma unroll
    for (int ii = 0; ii < UNROLL; ii++) {
      IndexType li = linearIndex + blockDim.x * gridDim.x * ii;
      if (li < totalElements) {
        const IndexType bOffset = li;
        b[bOffset] = src[ii]*(&rand.x)[ii]*scale;
        c[bOffset] = (mask_t)(&rand.x)[ii];
      }
    }
    __syncthreads();
  }
}

extern "C" void launch_hecbench_master_dropout_fused_vec1_f32(
    const float *a,
    float *b,
    uint8_t *mask,
    unsigned int total_elements,
    float p,
    uint64_t seed,
    uint64_t offset) {
  dim3 dim_block(256);
  dim3 grid_vec1(512);
  std::pair<uint64_t, uint64_t> rng_engine_inputs;
  rng_engine_inputs.first = seed;
  rng_engine_inputs.second = offset;
  fused_dropout_kernel<float, float, unsigned int, uint8_t>
      <<<grid_vec1, dim_block>>>(a, b, mask, total_elements, p, rng_engine_inputs);
}
