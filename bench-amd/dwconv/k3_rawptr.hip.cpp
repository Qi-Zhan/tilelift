#include <hip/hip_runtime.h>

__global__ void conv_depthwise2d_forward_rawptr_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int totalElements,
    int outputChannels,
    int inputWidth,
    int inputHeight,
    int outputWidth,
    int outputHeight)
{
  int linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
  if (linearIndex < totalElements) {
    int indtmp1 = linearIndex / outputWidth;
    int w = linearIndex - indtmp1 * outputWidth;
    int indtmp2 = indtmp1 / outputHeight;
    int h = indtmp1 - indtmp2 * outputHeight;
    indtmp1 = indtmp2;
    indtmp2 = indtmp1 / outputChannels;
    int c = indtmp1 - indtmp2 * outputChannels;
    int n = indtmp2;

    int inputChannel = c;
    int inputChannels = outputChannels;
    int weightOffset = c * 9;
    float value = bias[c];
    int offset0 = (n * inputChannels + inputChannel) * inputHeight * inputWidth;

    int h_in = h - 1;
    int w_in = w - 1;
    int h_clamped = h_in < 0 ? 0 : h_in;
    int w_clamped = w_in < 0 ? 0 : w_in;
    float active = ((h_in >= 0) && (w_in >= 0)) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;
    w_in = w;
    w_clamped = w_in;
    active = (h_in >= 0) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;
    w_in = w + 1;
    w_clamped = w_in < inputWidth ? w_in : inputWidth - 1;
    active = ((h_in >= 0) && (w_in < inputWidth)) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;

    h_in = h;
    h_clamped = h_in;
    w_in = w - 1;
    w_clamped = w_in < 0 ? 0 : w_in;
    active = (w_in >= 0) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;
    w_in = w;
    w_clamped = w_in;
    value += weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;
    w_in = w + 1;
    w_clamped = w_in < inputWidth ? w_in : inputWidth - 1;
    active = (w_in < inputWidth) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;

    h_in = h + 1;
    h_clamped = h_in < inputHeight ? h_in : inputHeight - 1;
    w_in = w - 1;
    w_clamped = w_in < 0 ? 0 : w_in;
    active = ((h_in < inputHeight) && (w_in >= 0)) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;
    w_in = w;
    w_clamped = w_in;
    active = (h_in < inputHeight) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    ++weightOffset;
    w_in = w + 1;
    w_clamped = w_in < inputWidth ? w_in : inputWidth - 1;
    active = ((h_in < inputHeight) && (w_in < inputWidth)) ? 1.0f : 0.0f;
    value += active * weight[weightOffset] * input[offset0 + h_clamped * inputWidth + w_clamped];
    output[linearIndex] = value;
  }
}

extern "C" void launch_hecbench_master_dwconv_k3_rawptr_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int n,
    int input_channels,
    int H,
    int W)
{
  int output_channels = input_channels;
  int output_size = n * output_channels * H * W;
  dim3 grid((output_size + 255) / 256);
  dim3 block(256);
  conv_depthwise2d_forward_rawptr_kernel<<<grid, block>>>(
      input, weight, bias, output, output_size, output_channels, W, H, W, H);
}
