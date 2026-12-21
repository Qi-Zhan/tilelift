// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-06-01). See LICENSES/GPL-3.0.txt.
#include <hip/hip_runtime.h>

#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_CA(dst, src, bytes) \
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))
#define CP_ASYNC_CG(dst, src, bytes) \
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(bytes))

template <const int BM = 128,
    const int BN = 256,
    const int BK = 16,
    const int TM = 8,
    const int TN = 16,
    const int OFFSET = 0>
__global__ void sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async_kernel(
    float* a, float* b, float* c, const int M, const int N, const int K) {
    // block(BN/TN, BM/TM) -> (x=16,y=16), 256 threads
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    // (16*128*4)=8KB (16*256*4)=16KB 24KB
    __shared__ float s_a[2][BK][BM + OFFSET];
    __shared__ float s_b[2][BK][BN + OFFSET];

    float r_load_a[8];
    float r_comp_a[TM];        // 8
    float r_comp_b[TN];        // 16
    float r_c[TM][TN]; // 8x16
    #pragma unroll
    for (int init_m = 0; init_m < TM; ++init_m) {
    #pragma unroll
      for (int init_n = 0; init_n < TN; ++init_n) {
        r_c[init_m][init_n] = 0.0f;
      }
    }

    // 256 threads, tx: 0~15, ty: 0~7
    // a: load 8 values per thread
    int load_a_smem_m = tid / 2;                // (0,1,2,...,128)
    int load_a_smem_k = (tid % 2 == 0) ? 0 : 8; // (0,8)
    // b: load 16 values per thread
    int load_b_smem_k = tid / 16;        // 0~15
    int load_b_smem_n = (tid % 16) * 16; // (0,16,32,...,256)
    int load_a_gmem_m = by * BM + load_a_smem_m;
    int load_b_gmem_n = bx * BN + load_b_smem_n;

    {
        // gmem -> smem
        int load_a_gmem_k = load_a_smem_k;
        int load_a_gmem_addr = load_a_gmem_m * K + load_a_gmem_k;
        int load_b_gmem_k = load_b_smem_k;
        int load_b_gmem_addr = load_b_gmem_k * N + load_b_gmem_n;

        // b: load 16 values per thread
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            FLOAT4(s_b[0][load_b_smem_k][load_b_smem_n + i]) =
                FLOAT4(b[load_b_gmem_addr + i]);
        }

// a: load 8 values per thread
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            FLOAT4(r_load_a[i]) = (FLOAT4(a[load_a_gmem_addr + i]));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // online transpose
            s_a[0][load_a_smem_k + i][load_a_smem_m] = r_load_a[i];
        }
    }
    __syncthreads();

    for (int bk = 1; bk < (K + BK - 1) / BK; bk++) {
        // gmem -> smem
        int smem_sel = (bk - 1) & 1;
        int smem_sel_next = bk & 1;

        int load_a_gmem_k = bk * BK + load_a_smem_k;
        int load_a_gmem_addr = load_a_gmem_m * K + load_a_gmem_k;
        int load_b_gmem_k = bk * BK + load_b_smem_k;
        int load_b_gmem_addr = load_b_gmem_k * N + load_b_gmem_n;

        // b: load 16 values per thread
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            FLOAT4(s_b[smem_sel_next][load_b_smem_k][load_b_smem_n + i]) =
                FLOAT4(b[load_b_gmem_addr + i]);
        }

// a: load 8 values per thread
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            FLOAT4(r_load_a[i]) = (FLOAT4(a[load_a_gmem_addr + i]));
        }

#pragma unroll
        for (int tk = 0; tk < BK; tk++) {
// smem -> regristers
#pragma unroll
            for (int r = 0; r < 8; r += 4) {
                FLOAT4(r_comp_a[r]) = FLOAT4(s_a[smem_sel][tk][ty * TM + r]);
            }
#pragma unroll
            for (int r = 0; r < 16; r += 4) {
                FLOAT4(r_comp_b[r]) = FLOAT4(s_b[smem_sel][tk][tx * TN + r]);
            }

#pragma unroll
            for (int tm = 0; tm < TM; tm++) {
#pragma unroll
                for (int tn = 0; tn < TN; tn++) {
                    r_c[tm][tn] = __fmaf_rn(r_comp_a[tm], r_comp_b[tn], r_c[tm][tn]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // online transpose
            s_a[smem_sel_next][load_a_smem_k + i][load_a_smem_m] = r_load_a[i];
        }

        __syncthreads();
    }

#pragma unroll
    for (int tk = 0; tk < BK; tk++) {
// smem -> regristers
#pragma unroll
        for (int r = 0; r < 8; r += 4) {
            FLOAT4(r_comp_a[r]) = FLOAT4(s_a[1][tk][ty * TM + r]);
        }
#pragma unroll
        for (int r = 0; r < 16; r += 4) {
            FLOAT4(r_comp_b[r]) = FLOAT4(s_b[1][tk][tx * TN + r]);
        }

#pragma unroll
        for (int tm = 0; tm < TM; tm++) {
#pragma unroll
            for (int tn = 0; tn < TN; tn++) {
                r_c[tm][tn] = __fmaf_rn(r_comp_a[tm], r_comp_b[tn], r_c[tm][tn]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; m++) {
#pragma unroll
        for (int n = 0; n < TN; n += 4) {
            int store_c_gmem_m = by * BM + ty * TM + m;
            int store_c_gmem_n = bx * BN + tx * TN + n;
            int store_c_gmem_addr = store_c_gmem_m * N + store_c_gmem_n;
            FLOAT4(c[store_c_gmem_addr]) = FLOAT4(r_c[m][n]);
        }
    }
}

extern "C" void launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(float *a, float *b, float *c, int M, int N, int K) {
  constexpr int BM = 128;
  constexpr int BN = 256;
  constexpr int BK = 16;
  constexpr int TM = 8;
  constexpr int TN = 16;

  dim3 block(BN / TN, BM / TM);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async_kernel<BM, BN, BK, TM, TN><<<grid, block>>>(a, b, c, M, N, K);
}
