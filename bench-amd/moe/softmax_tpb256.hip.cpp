// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.

#include <hip/hip_runtime.h>
#include "kernels.h"

extern "C" void launch_hecbench_master_moe_softmax_tpb256(
    const float *input,
    const bool *finished,
    float *output,
    int num_rows,
    int num_cols) {
  dim3 grid(num_rows);
  dim3 block(256);
  moeSoftmax<256><<<grid, block>>>(input, finished, output, num_cols);
}
