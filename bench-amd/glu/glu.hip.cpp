#include <hip/hip_runtime.h>
#include <math.h>

__global__
void glu_kernel(
   const int M,
   const int split_dim_size,
   const int N,
   const float* Xdata,
         float* Ydata)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= M * split_dim_size * N) return;

  const int xOffset = 2 * split_dim_size * N;
  const int yOffset = split_dim_size * N;
  const int i = index / split_dim_size / N;
  const int j = index / N % split_dim_size;
  const int k = index % N;
  const float x1 = Xdata[i * xOffset + j * N + k];
  const float x2 = Xdata[i * xOffset + (j + split_dim_size) * N + k];
  Ydata[i * yOffset + j * N + k] = x1 * (1.f / (1.f + expf(-x2)));
}

extern "C" void launch_hecbench_master_glu_f32(
    int M,
    int split_dim_size,
    int N,
    const float* Xdata,
    float* Ydata) {
  constexpr int block_size = 256;
  int numel = M * split_dim_size * N;
  int grid = (numel + block_size - 1) / block_size;
  glu_kernel<<<grid, block_size>>>(M, split_dim_size, N, Xdata, Ydata);
}
