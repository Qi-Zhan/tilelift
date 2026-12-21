// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_runtime.h>

__forceinline__ __host__ __device__
int flat_3dim(int id1, int id2, int id3, int dim2, int dim3) {
  return id1 * dim2 * dim3 + id2 * dim3 + id3;
}

template <typename T>
__global__
void concat (const T *__restrict__ inp1,
             const T *__restrict__ inp2,
                   T *output,
             int sz0, int sz2, int sz1_1, int sz1_2)
{
  int nele = sz0 * sz2 * (sz1_1 + sz1_2);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nele) return;

  float *dst_ptr = (float *)output + idx;
  int idx2 = idx % sz2;
  idx = idx / sz2;
  int idx1 = idx % (sz1_1 + sz1_2);
  int idx0 = idx / (sz1_1 + sz1_2);
  float *src_ptr;
  int sz1;
  if (idx1 < sz1_1) {
    sz1 = sz1_1;
    src_ptr = (float *)inp1;
  } else {
    idx1 -= sz1_1;
    sz1 = sz1_2;
    src_ptr = (float *)inp2;
  }
  src_ptr += flat_3dim(idx0, idx1, idx2, sz1, sz2);
  *dst_ptr = *src_ptr;
}

extern "C" void launch_hecbench_master_concat_f32(
    const float* inp1,
    const float* inp2,
    float* output,
    int sz0,
    int sz2,
    int sz1_1,
    int sz1_2) {
  constexpr int block_size = 256;
  int n = sz0 * sz2 * (sz1_1 + sz1_2);
  int nblock = (n + block_size - 1) / block_size;
  concat<float><<<nblock, block_size>>>(inp1, inp2, output, sz0, sz2, sz1_1, sz1_2);
}
