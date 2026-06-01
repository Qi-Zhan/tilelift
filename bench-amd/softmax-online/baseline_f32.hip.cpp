#include <hipcub/hipcub.hpp>
#include <hip/hip_runtime.h>
#include <math.h>
#include <type_traits>

struct Max {
  template <typename T, typename U>
  __device__ __forceinline__ typename std::common_type<T, U>::type
  operator()(T &&t, U &&u) const {
    return ((t) > (u)) ? (t) : (u);
  }
};

__global__ void softmax_forward_baseline_kernel(float *out,
                                                const float *inp,
                                                int N,
                                                int C) {
  int tid = threadIdx.x;
  if (tid >= C)
    return;

  int warpId = tid / warpSize;
  const int warpsPerBlock = blockDim.x / warpSize;
  int row = blockIdx.x * warpsPerBlock + warpId;

  if (row >= N)
    return;

  int laneId = tid % warpSize;
  const float *x = inp + row * C;
  float *const y = out + row * C;

  using WarpReduce = cub::WarpReduce<float>;
  __shared__ typename WarpReduce::TempStorage temp[32];

  float maxval = -INFINITY;
  for (int i = laneId; i < C; i += warpSize)
    maxval = max(x[i], maxval);
  maxval = WarpReduce(temp[warpId]).Reduce(maxval, Max());

  __syncwarp();

  maxval = __shfl_sync(0xFFFFFFFF, maxval, 0);

  float sumval = 0.0f;
  for (int i = laneId; i < C; i += warpSize)
    sumval += expf(x[i] - maxval);
  sumval = WarpReduce(temp[warpId]).Sum(sumval);

  sumval = __shfl_sync(0xFFFFFFFF, sumval, 0);

  for (int i = laneId; i < C; i += warpSize)
    y[i] = expf(x[i] - maxval) / sumval;
}

extern "C" void launch_hecbench_master_softmax_online_baseline_f32(
    float *out,
    const float *inp,
    int N,
    int C) {
  constexpr int block_size = 256;
  constexpr int warp_size = 32;
  dim3 grid((N * warp_size + block_size - 1) / block_size);
  dim3 block(block_size);
  softmax_forward_baseline_kernel<<<grid, block>>>(out, inp, N, C);
}
