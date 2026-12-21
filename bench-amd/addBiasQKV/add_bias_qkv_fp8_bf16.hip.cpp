// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

template<typename T1, typename T2>
struct FP8TrtAddQKVBiasParam {
    T1*          qkv_tgt;
    const T1*    qkv_src;
    const T2*    qkv_bias;
    const float* input_scale;
    const float* output_scale;
    const int    valid_word_num;
    const int    head_num;
    const int    size_per_head;
    const int    hidden_unit;
};

inline __device__ __nv_bfloat162 hmul2(__nv_bfloat162 x, __nv_bfloat162 y) {
  return __hmul2(x, y);
}

inline __device__ __nv_bfloat162 hadd2(__nv_bfloat162 x, __nv_bfloat162 y) {
  return __hadd2(x, y);
}

inline __device__ __nv_bfloat162 float_to_bfloat2(float val) {
  return __float2bfloat162_rn(val);
}

inline __device__ void fp8x4_e4m3_to_bfloat2(
    __nv_bfloat162* out1,
    __nv_bfloat162* out2,
    const __nv_fp8x4_e4m3* in)
{
  const char4 tmp_val = reinterpret_cast<const char4*>(in)[0];
  *out1 = __nv_bfloat162((float)reinterpret_cast<const __nv_fp8_e4m3*>(&tmp_val.x)[0],
                         (float)reinterpret_cast<const __nv_fp8_e4m3*>(&tmp_val.y)[0]);
  *out2 = __nv_bfloat162((float)reinterpret_cast<const __nv_fp8_e4m3*>(&tmp_val.z)[0],
                         (float)reinterpret_cast<const __nv_fp8_e4m3*>(&tmp_val.w)[0]);
}

__global__ void FP8TrtAddQKVBiasKernel(
    FP8TrtAddQKVBiasParam<__nv_fp8_e4m3, hip_bfloat16> param)
{
    using T1_4 = __nv_fp8x4_e4m3;
    using T2_2 = __nv_bfloat162;

    const T1_4* qkv_src_ptr = (T1_4*)(param.qkv_src + blockIdx.x * 3 * param.hidden_unit);
    const T2_2* bias_ptr    = (T2_2*)param.qkv_bias;
    T1_4*       qkv_tgt_ptr = (T1_4*)(param.qkv_tgt + blockIdx.x * 3 * param.hidden_unit);

    const int size_div_4   = param.size_per_head / 4;
    const int hidden_div_4 = param.hidden_unit / 4;
    const int src_id       = threadIdx.z * hidden_div_4 + threadIdx.y * size_div_4 + threadIdx.x;

    T2_2 val1, val2;
    fp8x4_e4m3_to_bfloat2(&val1, &val2, &qkv_src_ptr[src_id]);
    T2_2      input_scale_2  = float_to_bfloat2(__ldg(param.input_scale));
    T2_2      output_scale_2 = float_to_bfloat2(__ldg(param.output_scale));
    const int bias_id_0      = src_id * 2;
    val1                     = hmul2(hadd2(hmul2(val1, input_scale_2), bias_ptr[bias_id_0]), output_scale_2);
    val2                     = hmul2(hadd2(hmul2(val2, input_scale_2), bias_ptr[bias_id_0 + 1]), output_scale_2);

    qkv_tgt_ptr[(threadIdx.y * 3 * size_div_4 + threadIdx.z * size_div_4) + threadIdx.x] =
        __nv_fp8x4_e4m3(val1, val2);
}

extern "C" void launch_hecbench_master_add_bias_qkv_fp8_bf16(
    __nv_fp8_e4m3* qkv_tgt,
    const __nv_fp8_e4m3* qkv_src,
    const hip_bfloat16* qkv_bias,
    const float* input_scale,
    const float* output_scale,
    int valid_word_num,
    int head_num,
    int size_per_head) {
  FP8TrtAddQKVBiasParam<__nv_fp8_e4m3, hip_bfloat16> param{
      qkv_tgt,
      qkv_src,
      qkv_bias,
      input_scale,
      output_scale,
      valid_word_num,
      head_num,
      size_per_head,
      head_num * size_per_head};
  dim3 grid(param.valid_word_num);
  dim3 block(param.size_per_head / 4, param.head_num, 3);
  FP8TrtAddQKVBiasKernel<<<grid, block>>>(param);
}
