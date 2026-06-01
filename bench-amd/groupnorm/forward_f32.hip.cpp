#include <hip/hip_cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <hip/hip_runtime.h>

#define TPB 1024

__global__ void groupnorm_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int B, int C, int img_size, int group_size, int n_groups
) {
    namespace cg = cooperative_groups;
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);
    __shared__ float shared_sum[TPB/32];
    __shared__ float shared_sum2[TPB/32];
    int num_warps = blockDim.x / 32;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    int group_pixels = img_size * group_size;
    int g = blockIdx.x % n_groups;

    x += blockIdx.x * group_pixels;
    out += blockIdx.x * group_pixels;
    weight += g * group_size;
    bias += g * group_size;

    float thread_sum = 0.0f;
    float thread_sum2 = 0.0f;

    for (int i = threadIdx.x; i < group_pixels; i += blockDim.x) {
        float val = x[i];
        thread_sum += val;
        thread_sum2 += val * val;
    }

    float warp_sum = cg::reduce(warp, thread_sum, cg::plus<float>{});
    float warp_sum2 = cg::reduce(warp, thread_sum2, cg::plus<float>{});
    shared_sum[warp_id] = warp_sum;
    shared_sum2[warp_id] = warp_sum2;
    __syncthreads();

    warp_sum = (lane_id < num_warps) ? shared_sum[lane_id] : 0.0f;
    warp_sum2 = (lane_id < num_warps) ? shared_sum2[lane_id] : 0.0f;
    float block_sum = cg::reduce(warp, warp_sum, cg::plus<float>{});
    float block_sum2 = cg::reduce(warp, warp_sum2, cg::plus<float>{});

    block_sum /= group_pixels;
    block_sum2 /= group_pixels;
    float m = block_sum;
    float var = block_sum2 - m * m;
    float s = rsqrtf(var + 1e-5f);
    if (mean != nullptr && threadIdx.x == 0) {
        mean[blockIdx.x] = m;
    }
    if (rstd != nullptr && threadIdx.x == 0) {
        rstd[blockIdx.x] = s;
    }

    for (int i = threadIdx.x; i < group_pixels; i += blockDim.x) {
        int c = i / img_size;
        float n = s * (x[i] - m);
        out[i] = n * weight[c] + bias[c];
    }
}

extern "C" void launch_hecbench_master_groupnorm_forward_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    float* mean,
    float* rstd,
    int B,
    int C,
    int img_size,
    int group_size,
    int n_groups) {
  constexpr int block_size = TPB;
  dim3 grid(B * n_groups);
  dim3 block(block_size);
  groupnorm_forward_kernel<<<grid, block>>>(
      x, weight, bias, out, mean, rstd, B, C, img_size, group_size, n_groups);
}
