// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#define threadX 64
#define threadBS 1

constexpr int bs = 128;
constexpr int W = 81;
constexpr int H = 8732;

__inline__ __device__ float h2f(__half x) { return __half2float(x); }

template <typename scalar_t, typename gscalar_t>
__global__ void loss_bwd(
    const scalar_t* __restrict__ log_softmax,
    const gscalar_t* __restrict__ grad_output,
    const gscalar_t* __restrict__ grad_output_neg,
    const int64_t* __restrict__ target,
    const scalar_t* __restrict__ weight,
    const int64_t* __restrict__ mask,
    gscalar_t* __restrict__ grad_predict);

template <>
__global__ void loss_bwd<__half, __half>(
    const __half* __restrict__ log_softmax,
    const __half* __restrict__ grad_output,
    const __half* __restrict__ grad_output_neg,
    const int64_t* __restrict__ target,
    const __half* __restrict__ weight,
    const int64_t* __restrict__ mask,
    __half* __restrict__ grad_predict)
{
  int local_id_x = threadIdx.x;
  int group_id_bs = blockIdx.y;
  int group_id_x = blockIdx.x;

  int linear_x_id = group_id_x * threadX + local_id_x;
  if (linear_x_id >= H) return;

  int offset2d = group_id_bs * H + linear_x_id;
  int idx = target[offset2d];
  int sum_offset = group_id_bs * W * H + idx * H + linear_x_id;

  __half tmp_grad;
  if (mask[offset2d])
    tmp_grad = __hneg(__hadd(grad_output[offset2d], grad_output_neg[offset2d]));
  else
    tmp_grad = __hneg(grad_output[offset2d]);

  tmp_grad = __hmul(tmp_grad, weight[offset2d]);

  float sum_value = h2f(__hmul(tmp_grad, log_softmax[sum_offset]));

  #pragma unroll
  for (int i = 0; i < W; ++i) {
    int in_offset = group_id_bs * W * H + i * H + linear_x_id;
    float tmp_sfm = h2f(hexp(log_softmax[in_offset])) * sum_value;
    float res = 0.f;
    if (i == idx) {
      res = h2f(tmp_grad) - tmp_sfm;
    } else {
      res = -tmp_sfm;
    }
    grad_predict[in_offset] = res;
  }
}

extern "C" void launch_hecbench_master_cross_entropy_loss_bwd_f16(
    const __half* log_softmax,
    const __half* grad_output,
    const __half* grad_output_neg,
    const int64_t* target,
    const __half* weight,
    const int64_t* mask,
    __half* grad_predict) {
  dim3 blocks(threadX, threadBS);
  dim3 grids((H + threadX - 1) / threadX, bs);
  loss_bwd<__half, __half><<<grids, blocks>>>(
      log_softmax,
      grad_output,
      grad_output_neg,
      target,
      weight,
      mask,
      grad_predict);
}
