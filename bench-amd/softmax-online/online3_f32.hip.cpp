#include <hip/hip_runtime.h>
#include <math.h>

__global__ void softmax_forward_online_kernel3(float *__restrict__ out,
                                               const float *__restrict__ inp,
                                               int N,
                                               int C) {
  __shared__ float smem[1024];

  int row = blockIdx.x;
  if (row >= N)
    return;

  const float *x = inp + row * C;
  float *y = out + row * C;
  float maxval = -INFINITY;
  float sumval = 0.0f;

  int tid = threadIdx.x;
  for (int i = tid; i < C; i += blockDim.x) {
    float v = x[i];
    if (v > maxval) {
      sumval *= expf(maxval - v);
      maxval = v;
    }
    sumval += expf(v - maxval);
  }

  smem[tid] = maxval;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
    __syncthreads();
  }

  float row_max = smem[0];
  __syncthreads();

  smem[tid] = sumval * expf(maxval - row_max);
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  float row_sum = smem[0];
  __syncthreads();

  for (int i = tid; i < C; i += blockDim.x)
    y[i] = expf(x[i] - row_max) / row_sum;
}

extern "C" void launch_hecbench_master_softmax_online3_f32(
    float *out,
    const float *inp,
    int N,
    int C) {
  constexpr int block_size = 256;
  dim3 grid(N);
  dim3 block(block_size);
  softmax_forward_online_kernel3<<<grid, block>>>(out, inp, N, C);
}
