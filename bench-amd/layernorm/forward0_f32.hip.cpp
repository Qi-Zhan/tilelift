#include <hip/hip_runtime.h>
#include <cstdint>
#include "reduce.cuh"
#include "utils.cuh"

__device__ __forceinline__ void store_float(float *ptr, float value) {
    *ptr = value;
}

template <int UNROLL>
__global__
void layernorm_forward_kernel0(float* __restrict__ out, float* __restrict__ mean, float* __restrict__ rstd,
                               const float*  __restrict__ inp, const float*  __restrict__ weight,
                               const float* __restrict__ bias, int N, int C)
{
    const int BLOCKSIZE = blockDim.x;
    const int bid       = blockIdx.x;
    const int warp_id   = threadIdx.x / THREADS_PER_WARP;
    const int lane_id   = threadIdx.x % THREADS_PER_WARP;

    const float *input_ptr  = inp + bid * C;
    const float *weight_ptr = weight;
    const float *bias_ptr   = bias;
    float       *output_ptr = out + bid * C;

    const int start_offset = warp_id * THREADS_PER_WARP * UNROLL + lane_id * UNROLL;
    float     ld_input_regs[UNROLL];
    float     local_sum = 0.0f;
    for (int64_t offset = start_offset; offset < C; offset += (BLOCKSIZE * UNROLL)) {
        load_data<float, UNROLL>(input_ptr + offset, ld_input_regs);
#pragma unroll
        for (int i = 0; i < UNROLL; ++i) {
            const float val = static_cast<float>(ld_input_regs[i]);
            local_sum += val;
        }
    }

    const float mean_sum = BlockReduce<SumOp, float>(local_sum) / static_cast<float>(C);
    if (threadIdx.x == 0)
      store_float(mean + bid, mean_sum);

    local_sum = 0.0f;
    for (int64_t offset = start_offset; offset < C; offset += (BLOCKSIZE * UNROLL)) {
        load_data<float, UNROLL>(input_ptr + offset, ld_input_regs);
#pragma unroll
        for (int i = 0; i < UNROLL; ++i) {
            const float diff = static_cast<float>(ld_input_regs[i]) - mean_sum;
            local_sum += diff * diff;
        }
    }
    const float mean_square = BlockReduce<SumOp, float>(local_sum) / static_cast<float>(C);
    float s = rsqrtf(mean_square + 1e-5f);
    if(threadIdx.x == 0 && rstd != nullptr) {
        store_float(rstd + bid, s);
    }

    float st_regs[UNROLL];
    float ld_weight_regs[UNROLL];
    float ld_bias_regs[UNROLL];

    for (int64_t offset = start_offset; offset < C; offset += (BLOCKSIZE * UNROLL)) {
        load_data<float, UNROLL>(input_ptr + offset, ld_input_regs);
        load_data<float, UNROLL>(weight_ptr + offset, ld_weight_regs);
        load_data<float, UNROLL>(bias_ptr + offset, ld_bias_regs);

#pragma unroll
        for (int i = 0; i < UNROLL; ++i) {
            float n = (static_cast<float>(ld_input_regs[i]) - mean_sum) * s;
            st_regs[i] = n * static_cast<float>(ld_weight_regs[i]) +
                         static_cast<float>(ld_bias_regs[i]);
        }
        store_data<float, UNROLL>(output_ptr + offset, st_regs);
    }
}

extern "C" void launch_hecbench_master_layernorm_forward0_f32(
    float* out,
    float* mean,
    float* rstd,
    const float* inp,
    const float* weight,
    const float* bias,
    int N,
    int C) {
  constexpr int block_size = 256;
  constexpr int unroll = sizeof(float4) / sizeof(float);
  layernorm_forward_kernel0<unroll>
      <<<N, block_size>>>(out, mean, rstd, inp, weight, bias, N, C);
}
