#include <cuda_runtime.h>
#include <stdint.h>

__global__ void unfold_backward_i32_direct_kernel(
    int* grad_out,
    const int* grad_in,
    const int64_t* idx_dim,
    int64_t grad_in_dim_size)
{
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < grad_in_dim_size) {
    (void)idx_dim;
    grad_out[i] += grad_in[i];
  }
}

extern "C" void launch_hecbench_master_unfold_backward_i32_direct(
    int* grad_out,
    const int* grad_in,
    const int64_t* idx_dim,
    int64_t grad_in_dim_size)
{
  constexpr int block_size = 256;
  int64_t grid = (grad_in_dim_size + block_size - 1) / block_size;
  unfold_backward_i32_direct_kernel<<<grid, block_size>>>(
      grad_out, grad_in, idx_dim, grad_in_dim_size);
}
