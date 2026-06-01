#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <math.h>

struct Max
{
  template <typename T, typename U>
  __device__ __forceinline__
  typename std::common_type<T, U>::type
    operator()(T &&t, U &&u) const
  {
    return ((t) > (u)) ? (t) : (u);
  }
};

__global__
void mha (
   const float *__restrict__ q,
   const float *__restrict__ k,
   const float *__restrict__ v,
   const int beam_size,
   const int n_steps,
   const int qk_col,
   const int v_col,
   const int nhead,
   const float scale,
   const int THRESHOLD,
   float *__restrict__ dst)
{
  int dim_per_head = qk_col / nhead;
  int candidate_id = blockIdx.x / nhead;
  int head_id = blockIdx.x % nhead;

  typedef hipcub::BlockReduce<float, 256> BlockReduce;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  extern __shared__ float buffer[];
  float *sq = buffer;
  float *logits = buffer + dim_per_head;

  int pos = candidate_id * qk_col + head_id * dim_per_head + threadIdx.x;
  if(threadIdx.x < dim_per_head)  {
    sq[threadIdx.x] = q[pos];
  }
  __syncthreads();

  float summ = 0.f;
  if(threadIdx.x < n_steps)
  {
    const float *k2 = k + candidate_id * qk_col * n_steps + head_id * dim_per_head + threadIdx.x * qk_col;
    for (int i = 0; i < dim_per_head; i++)
      summ += sq[i] * k2[i];
    summ *= scale;
  }

  __shared__ float s_max_val;
  __shared__ float s_sum;

  float local_i = threadIdx.x < n_steps ? summ : -1e-20f;
  float local_o;

  float max_val = BlockReduce(temp_storage).Reduce(local_i, Max());

  if(threadIdx.x == 0) {
    s_max_val = max_val;
  }
  __syncthreads();

  local_i -= s_max_val;

  if(local_i < -THRESHOLD) local_i = -THRESHOLD;

  local_o = expf(local_i);

  float val = (threadIdx.x < n_steps) ? local_o : 0.f;
  val = BlockReduce(temp_storage).Sum(val);
  if(threadIdx.x == 0) s_sum = val;
  __syncthreads();

  if(threadIdx.x < n_steps) {
    logits[threadIdx.x] = local_o / s_sum;
  }
  __syncthreads();

  summ = 0.f;
  if(threadIdx.x < dim_per_head)
  {
    int tid = candidate_id * v_col * n_steps + head_id * dim_per_head + threadIdx.x;
    for(int i = 0; i < n_steps; ++i)
      summ += logits[i] * v[tid + i * v_col];
    dst[candidate_id * v_col + head_id * dim_per_head + threadIdx.x] = summ;
  }
}

extern "C" void launch_hecbench_master_attention_multihead_mha_f32(
    const float *q,
    const float *k,
    const float *v,
    float *dst) {
  constexpr int beamsize = 4;
  constexpr int nhead = 16;
  constexpr int dim_feature = nhead * 256;
  constexpr int n_steps = 9;
  constexpr int qk_col = dim_feature;
  constexpr int v_col = dim_feature;
  constexpr int THRESHOLD = 64;
  constexpr float scale = 0.0625f;
  dim3 grid(nhead * beamsize);
  dim3 block(qk_col / nhead);
  const int shared_size = sizeof(float) * ((qk_col / nhead) + n_steps);
  mha<<<grid, block, shared_size, 0>>>(
      q, k, v, beamsize, n_steps, qk_col, v_col, nhead, scale, THRESHOLD, dst);
}
