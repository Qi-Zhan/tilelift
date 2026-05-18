#include <cuda.h>
#include <stdint.h>

__global__ void write_indices_scalar_dims(
    int64_t* inp,
    int64_t nzero,
    int64_t nrows,
    int64_t ncols)
{
  int64_t index = threadIdx.x + blockIdx.x * blockDim.x;
  if (index < nzero) {
    int64_t idx_flat = inp[index];
    inp[index + nzero] = idx_flat % ncols;
    inp[index] = (idx_flat / ncols) % nrows;
  }
}

extern "C" void launch_hecbench_master_nonzero_write_indices_i64_scalar_dims(
    int64_t* indices,
    int64_t nzero,
    int64_t nrows,
    int64_t ncols)
{
  const int nthreads = 256;
  const int nblocks = (nzero + nthreads - 1) / nthreads;
  write_indices_scalar_dims<<<nblocks, nthreads>>>(indices, nzero, nrows, ncols);
}
