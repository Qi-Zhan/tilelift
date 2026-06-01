#include <hip/hip_runtime.h>
#include "../tensorAccessor/tensorAccessor.h"

template <typename T, size_t N, template <typename U> class PtrTraits = DefaultPtrTraits>
using PackedTensorAccessor32 = GenericPackedTensorAccessor<T, N, PtrTraits, int>;

template <int kSize, typename scalar_t, typename acc_t, typename index_t>
__global__ void conv_depthwise2d_forward_kernel(
    const PackedTensorAccessor32<scalar_t, 4, RestrictPtrTraits> input,
          PackedTensorAccessor32<scalar_t, 4, RestrictPtrTraits> output,
    const PackedTensorAccessor32<scalar_t, 4, RestrictPtrTraits> weight,
    const PackedTensorAccessor32<scalar_t, 1, RestrictPtrTraits> bias,
    bool biasEnabled,
    index_t totalElements,
    const int outputChannels,
    const int depthwiseMultiplier,
    const int inputWidth, const int inputHeight,
    const int outputWidth, const int outputHeight,
    const int kernelWidth, const int kernelHeight,
    const int strideWidth, const int strideHeight,
    const int padWidth, const int padHeight,
    const int dilationWidth, const int dilationHeight)
{
  const int KW_LIMIT = (kSize != 0) ? kSize : kernelWidth;
  const int KH_LIMIT = (kSize != 0) ? kSize : kernelHeight;

  index_t linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
  if (linearIndex < totalElements) {
    int indtmp1 = linearIndex/outputWidth;
    const int w = linearIndex - indtmp1 * outputWidth;
    int indtmp2 = indtmp1/outputHeight;
    const int h = indtmp1 - indtmp2 * outputHeight;
    indtmp1 = indtmp2;
    indtmp2 = indtmp1/outputChannels;
    const int c = indtmp1 - indtmp2 * outputChannels;
    const int n = indtmp2;

    int inputChannel = c;
    int inputChannels = outputChannels;
    if (depthwiseMultiplier !=1) {
      inputChannel /= depthwiseMultiplier;
      inputChannels /= depthwiseMultiplier;
    }

    int weightOffset = c * kernelHeight * kernelWidth;

    acc_t value = biasEnabled ? static_cast<acc_t>(bias.data()[c]) : acc_t(0);
    const index_t offset0 = (n * inputChannels + inputChannel) * inputHeight * inputWidth;
    #pragma unroll
    for (int kH = 0; kH < KH_LIMIT; ++kH) {
      #pragma unroll
      for (int kW = 0; kW < KW_LIMIT; ++kW) {
        const int h_in = -padHeight + h * strideHeight + kH * dilationHeight;
        const int w_in = -padWidth + w * strideWidth + kW * dilationWidth;

        if ((h_in >= 0) && (h_in < inputHeight) && (w_in >= 0) && (w_in < inputWidth)) {
          const index_t offset = offset0 + h_in * inputWidth + w_in;
          value += (static_cast<acc_t>(weight.data()[weightOffset]) *
                    static_cast<acc_t>(input.data()[offset]));
        }
        ++weightOffset;
      }
    }
    output.data()[linearIndex] = static_cast<scalar_t>(value);
  }
}

extern "C" void launch_hecbench_master_dwconv_k3_packed_f32(
    float *input,
    float *weight,
    float *bias,
    float *output,
    int n,
    int input_channels,
    int H,
    int W) {
  constexpr int m = 1;
  constexpr int kH = 3;
  constexpr int kW = 3;
  constexpr int padH = 1;
  constexpr int padW = 1;
  constexpr int strideH = 1;
  constexpr int strideW = 1;
  constexpr int dilateH = 1;
  constexpr int dilateW = 1;

  int output_channels = input_channels * m;
  int input_sizes[] = {n, input_channels, H, W};
  int input_stride_sizes[] = {input_channels * H * W, H * W, W, 1};
  int weight_sizes[] = {output_channels, 1, kH, kW};
  int weight_stride_sizes[] = {kH * kW, kH * kW, kW, 1};
  int bias_size = output_channels;
  int bias_stride_sizes[] = {1};
  int output_sizes[] = {n, output_channels, H, W};
  int output_stride_sizes[] = {output_channels * H * W, H * W, W, 1};

  PackedTensorAccessor32<float, 4, RestrictPtrTraits> input_a(input, input_sizes, input_stride_sizes);
  PackedTensorAccessor32<float, 4, RestrictPtrTraits> weight_a(weight, weight_sizes, weight_stride_sizes);
  PackedTensorAccessor32<float, 1, RestrictPtrTraits> bias_a(bias, &bias_size, bias_stride_sizes);
  PackedTensorAccessor32<float, 4, RestrictPtrTraits> output_a(output, output_sizes, output_stride_sizes);

  int output_size = n * output_channels * H * W;
  dim3 grid((output_size + 255) / 256);
  dim3 block(256);
  conv_depthwise2d_forward_kernel<3, float, float, int><<<grid, block>>>(
      input_a, output_a, weight_a, bias_a, true, output_size, output_channels, m,
      W, H, W, H, kW, kH, strideW, strideH, padW, padH, dilateW, dilateH);
}
