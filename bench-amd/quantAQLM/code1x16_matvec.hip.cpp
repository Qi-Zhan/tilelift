// Modified by TileLift contributors for the HIP benchmark (2026-06-01). See THIRD_PARTY.md.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

const int F = 9;
const int THREAD_M = 16;

inline int ceildiv(int a, int b) { return (a + b - 1) / b; }

__global__ void Code1x16MatVec(
    const int4* __restrict__ A, const int4* __restrict__ B,
    int4* __restrict__ C, const int4* __restrict__ codebook, const int prob_m,
    const int prob_k,
    const int4 codebook_a_sizes,
    const int codebook_stride) {
  int a_gl_stride = prob_k / 8 / 8;
  int a_gl_rd = (blockDim.x / warpSize) * blockIdx.x + (threadIdx.x / warpSize);
  bool pred = a_gl_rd < prob_m;

  if (pred) {
    auto codebook_size = &codebook_a_sizes.x;
    while (a_gl_rd >= *codebook_size) {
      codebook += codebook_stride;
      ++codebook_size;
    }
  }

  int b_gl_rd = 0;
  int c_gl_wr = a_gl_rd;
  a_gl_rd = a_gl_stride * a_gl_rd + threadIdx.x % warpSize;
  int a_gl_end = a_gl_rd + a_gl_stride - threadIdx.x % warpSize;

  __shared__ int4 sh_b[32 * F];
  float res = 0;

  int iters = (prob_k / 8 + 8 * warpSize - 1) / (8 * warpSize);
  while (iters--) {
    __syncthreads();
    for (int i = threadIdx.x; i < warpSize * 8; i += blockDim.x) {
      if (b_gl_rd + i < prob_k / 8) sh_b[F * (i / 8) + i % 8] = B[b_gl_rd + i];
    }
    __syncthreads();
    b_gl_rd += warpSize * 8;

    int b_sh_rd = F * (threadIdx.x % warpSize);
    if (pred && a_gl_rd < a_gl_end) {
      const uint16_t* enc = reinterpret_cast<const uint16_t*>(&A[a_gl_rd]);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint32_t dec[4];
        int4 t = codebook[enc[i]];
        dec[0] = t.x;
        dec[1] = t.y;
        dec[2] = t.z;
        dec[3] = t.w;

        half2* a = reinterpret_cast<half2*>(&dec);
        half2* b = reinterpret_cast<half2*>(&sh_b[b_sh_rd]);
        half2 res2 = {};
#pragma unroll
        for (int j = 0; j < 4; j++) res2 = __hfma2(a[j], b[j], res2);
        res += __half2float(reinterpret_cast<half&>(res2.x)) + __half2float(reinterpret_cast<half&>(res2.y));
        b_sh_rd++;
      }
      a_gl_rd += warpSize;
    }
  }

  if (pred) {
#pragma unroll
    for (int i = warpSize/2; i > 0; i /= 2) res += __shfl_down_sync(0xffffffff, res, i);
    if (threadIdx.x % warpSize == 0) {
      reinterpret_cast<__half*>(C)[c_gl_wr] = __float2half(res);
    }
  }
}

extern "C" void launch_hecbench_master_quant_aqlm_code1x16_matvec(
    const int4 *A,
    const int4 *B,
    int4 *C,
    const int4 *codebook,
    int prob_m,
    int prob_k,
    int4 codebook_a_sizes,
    int codebook_stride) {
  constexpr int threads = 32 * THREAD_M;
  int blocks = ceildiv(prob_m, THREAD_M);
  Code1x16MatVec<<<blocks, threads, sizeof(int4) * 32 * F, 0>>>(
      A, B, C, codebook, prob_m, prob_k, codebook_a_sizes, codebook_stride);
}
