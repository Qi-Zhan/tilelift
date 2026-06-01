#include <hip/hip_runtime.h>
#include <stdint.h>

#define MAX_DIMS 2

template<typename index_t>
struct TensorDims {
  index_t sizes[MAX_DIMS];
};

template <typename index_t>
__global__
void write_indices(int64_t* inp, TensorDims<index_t> dims, int ndim, index_t nzero)
{
  auto index = threadIdx.x + blockIdx.x * blockDim.x;
  if (index < nzero) {
    index_t div = 1;
    int64_t idx_flat = inp[index];
    #pragma unroll
    for (int dim = MAX_DIMS; dim >= 0; dim--) {
      if (dim > ndim - 1) continue;
      auto dim_size = dims.sizes[dim];
      inp[index + dim * nzero] = (idx_flat / div) % dim_size;
      div *= dim_size;
    }
  }
}

extern "C" void launch_hecbench_master_nonzero_write_indices_i64(
    int64_t* indices,
    int64_t nzero,
    int64_t nrows,
    int64_t ncols) {
  TensorDims<int64_t> dims;
  dims.sizes[0] = nrows;
  dims.sizes[1] = ncols;
  const int ndim = 2;
  const int nthreads = 256;
  const int nblocks = (nzero + nthreads - 1) / nthreads;
  write_indices<int64_t><<<nblocks, nthreads>>>(indices, dims, ndim, nzero);
}
