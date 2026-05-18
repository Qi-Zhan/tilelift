#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "block_load.h"
#include "block_store.h"

template <int STOCHASTIC>
__host__ __device__ uint8_t
dQuantize(float* smem_code, const float rand, float x)
{
  int pivot = 127;
  int upper_pivot = 255;
  int lower_pivot = 0;

  float lower = -1.0f;
  float upper = 1.0f;

  float val = smem_code[pivot];
  for(int i = 64; i > 0; i>>=1)
  {
    if(x > val)
    {
      lower_pivot = pivot;
      lower = val;
      pivot+=i;
    }
    else
    {
      upper_pivot = pivot;
      upper = val;
      pivot-=i;
    }
    val = smem_code[pivot];
  }

  if(upper_pivot == 255)
    upper = smem_code[upper_pivot];
  if(lower_pivot == 0)
    lower = smem_code[lower_pivot];

  if(!STOCHASTIC)
  {
    if(x > val)
    {
      float midpoint = (upper+val)*0.5f;
      if(x > midpoint)
        return upper_pivot;
      else
        return pivot;
    }
    else
    {
      float midpoint = (lower+val)*0.5f;
      if(x < midpoint)
        return lower_pivot;
      else
        return pivot;
    }
  }
  else
  {
    if(x > val)
    {
      float dist_to_upper = fabsf(upper-x);
      float dist_full = upper-val;
      if(rand >= dist_to_upper/dist_full) return upper_pivot;
      else return pivot;
    }
    else
    {
      float dist_to_lower = fabsf(lower-x);
      float dist_full = val-lower;
      if(rand >= dist_to_lower/dist_full) return lower_pivot;
      else return pivot;
    }
  }
}

#define NUM 4

template<int TH, int BLOCK_SIZE>
__global__ void kQuantize(const float *__restrict__ code,
                          const float * __restrict__ A,
                          uint8_t *out, const int n)
{
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_full = gridDim.x * BLOCK_SIZE;
  const int base_idx = bid * BLOCK_SIZE;

  float vals[NUM];
  uint8_t qvals[NUM];

  typedef BlockLoad<float, TH, NUM> LoadFloat;
  typedef BlockStore<uint8_t, TH, NUM> StoreChar;

  __shared__ typename LoadFloat::TempStorage loadf_storage;
  __shared__ typename StoreChar::TempStorage storec_storage;
  __shared__ float smem_code[256];

  for (int i = tid; i < 256; i += blockDim.x)
  {
    smem_code[i] = code[i];
  }

  for (int i = base_idx; i < n; i += n_full)
  {
    int valid_items = min(n - i, BLOCK_SIZE);

    LoadFloat(loadf_storage).Load(&(A[i]), vals, valid_items);

    __syncthreads();

    #pragma unroll
    for(int j = 0; j < NUM; j++)
      qvals[j] = dQuantize<0>(smem_code, 0.0f, vals[j]);

    StoreChar(storec_storage).Store(&(out[i]), qvals, valid_items);
  }
}

extern "C" void launch_hecbench_master_quant_bnb_kquantize(
    const float *code,
    const float *A,
    uint8_t *out,
    int n) {
  constexpr int block_size = 256;
  dim3 grid((n + block_size - 1) / block_size);
  dim3 block(block_size);
  kQuantize<block_size, block_size><<<grid, block>>>(code, A, out, n);
}
