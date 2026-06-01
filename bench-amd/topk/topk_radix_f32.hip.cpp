#include <hip/hip_runtime.h>
#include "topk_per_row_kernels.h"

extern "C" void launch_hecbench_master_topk_radix_f32(
    float* values,
    int32_t* topk_ids,
    float* topk_out,
    int32_t topk,
    int32_t batch_size,
    int32_t hidden_size) {
  const int64_t stride0 = -1;
  const int64_t stride1 = 1;
  topk_radix<float, int32_t>(
      values,
      topk_ids,
      topk_out,
      topk,
      true,
      nullptr,
      nullptr,
      stride0,
      stride1,
      batch_size,
      hidden_size);
}
