
#include <hip/hip_runtime.h>
#include "src/cuda/dcn_v2_im2col_cuda.hip.cpp"

extern "C" void launch_hecbench_master_deformable_im2col_f32(
    int n,
    const float *data_im,
    const float *data_offset,
    const float *data_mask,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int channel_per_deformable_group,
    int batch_size,
    int num_channels,
    int deformable_group,
    int height_col,
    int width_col,
    float *data_col) {
  modulated_deformable_im2col_gpu_kernel<<<GET_BLOCKS(n), CUDA_NUM_THREADS>>>(
      n,
      data_im,
      data_offset,
      data_mask,
      height,
      width,
      kernel_h,
      kernel_w,
      pad_h,
      pad_w,
      stride_h,
      stride_w,
      dilation_h,
      dilation_w,
      channel_per_deformable_group,
      batch_size,
      num_channels,
      deformable_group,
      height_col,
      width_col,
      data_col);
}
