#include <hip/hip_runtime.h>
#include "kernels.h"

extern "C" void launch_hecbench_master_scatter_add2_f32(
    const int *indexes,
    const float *source,
    float *outputs,
    int batch_size,
    int output_size,
    int vector_dim) {
  constexpr int thread_x = 32;
  constexpr int thread_y = MAX_THREADS_PER_BLOCK / 32;
  dim3 threads(thread_x, thread_y);
  dim3 blocks(batch_size / WORK_SIZE + 1);
  int shared_mem =
      (output_size * vector_dim + MAX_THREADS_PER_BLOCK) * sizeof(float);
  scatterAdd2_kernel<<<blocks, threads, shared_mem>>>(
      indexes, source, outputs, batch_size, output_size, vector_dim);
}
