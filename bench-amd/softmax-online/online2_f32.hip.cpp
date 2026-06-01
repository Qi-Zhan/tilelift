#include <hip/hip_runtime.h>
#include <math.h>

__global__ void softmax_forward_online_kernel2(
    float* out,
    const float* inp,
    int N,
    int C) {
  int tid = threadIdx.x;
  if (tid >= C) return;

  int warpId = tid / warpSize;
  const int warpsPerBlock = blockDim.x / warpSize;
  int row = blockIdx.x * warpsPerBlock + warpId;

  if (row >= N) return;

  int laneId = tid % warpSize;
  const float* x = inp + row * C;
  float* const y = out + row * C;

  float maxval = -INFINITY, sumval = 0.0f, bigger;
  for (int i = laneId; i < C; i += warpSize) {
    bigger = fmaxf(maxval, x[i]);
    sumval = sumval * expf(maxval - bigger) + expf(x[i] - bigger);
    maxval = bigger;
  }

  float offsetMaxval, offsetSumval;
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    __syncwarp();
    offsetMaxval = __shfl_down_sync(0xFFFFFFFFFFFFFFFFull, maxval, offset);
    offsetSumval = __shfl_down_sync(0xFFFFFFFFFFFFFFFFull, sumval, offset);
    if (offsetMaxval > maxval) {
      sumval *= expf(maxval - offsetMaxval);
      maxval = offsetMaxval;
    } else {
      offsetSumval *= expf(offsetMaxval - maxval);
    }
    sumval += offsetSumval;
  }

  maxval = __shfl_sync(0xFFFFFFFFFFFFFFFFull, maxval, 0);
  sumval = __shfl_sync(0xFFFFFFFFFFFFFFFFull, sumval, 0);

  for (int i = laneId; i < C; i += warpSize) {
    y[i] = expf(x[i] - maxval) / sumval;
  }
}

extern "C" void launch_hecbench_master_softmax_online2_f32(
    float* out,
    const float* inp,
    int N,
    int C) {
  constexpr int block_size = 256;
  constexpr int warp_size = 32;
  dim3 grid((N * warp_size + block_size - 1) / block_size);
  dim3 block(block_size);
  softmax_forward_online_kernel2<<<grid, block>>>(out, inp, N, C);
}
