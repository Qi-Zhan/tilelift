
#include <hip/hip_runtime.h>
#include "reduce.cuh"
#include "utils.cuh"

template <typename T, int UNROLL>
__global__
void rmsnorm_fwd_two_scan_kernel(const T *__restrict__ input,
                                 const T *__restrict__ gamma,
                                       T *output,
                                 const int64_t inner_len, const float epsilon)
{
    const int BLOCKSIZE = blockDim.x;
    const int bid       = blockIdx.x;
    const int warp_id   = threadIdx.x / THREADS_PER_WARP;
    const int lane_id   = threadIdx.x % THREADS_PER_WARP;

    const T *input_ptr  = input + bid * inner_len;
    const T *gamma_ptr  = gamma;
    T       *output_ptr = output + bid * inner_len;

    const int start_offset = warp_id * THREADS_PER_WARP * UNROLL + lane_id * UNROLL;
    T         ld_input_regs[UNROLL];
    float     local_squares_sum = 0.0f;
    for (int64_t offset = start_offset; offset < inner_len; offset += (BLOCKSIZE * UNROLL)) {
        load_data<T, UNROLL>(input_ptr + offset, ld_input_regs);
#pragma unroll
        for (int i = 0; i < UNROLL; ++i) {
            const float val = static_cast<float>(ld_input_regs[i]);
            local_squares_sum += (val * val);
        }
    }

    const float mean_square = BlockReduce<SumOp, float>(local_squares_sum) / static_cast<float>(inner_len);
    const float norm_factor = rsqrtf(mean_square + epsilon);

    T ld_gamma_regs[UNROLL];
    T st_regs[UNROLL];
    for (int64_t offset = start_offset; offset < inner_len; offset += (BLOCKSIZE * UNROLL)) {
        load_data<T, UNROLL>(input_ptr + offset, ld_input_regs);
        load_data<T, UNROLL>(gamma_ptr + offset, ld_gamma_regs);

#pragma unroll
        for (int i = 0; i < UNROLL; ++i) {
            float val = static_cast<float>(ld_input_regs[i]) * norm_factor *
                        static_cast<float>(ld_gamma_regs[i]);
            st_regs[i] = static_cast<T>(val);
        }
        store_data<T, UNROLL>(output_ptr + offset, st_regs);
    }
}

extern "C" void launch_hecbench_master_rmsnorm_two_scan_f32(
    const float* input,
    const float* gamma,
    float* output,
    int64_t inner_len,
    int64_t outer_len,
    float epsilon) {
  constexpr int block_size = 256;
  constexpr int unroll = sizeof(uint4) / sizeof(float);
  dim3 block_dim(block_size, 1, 1);
  dim3 grid_dim(outer_len, 1, 1);
  rmsnorm_fwd_two_scan_kernel<float, unroll>
      <<<grid_dim, block_dim>>>(input, gamma, output, inner_len, epsilon);
}
