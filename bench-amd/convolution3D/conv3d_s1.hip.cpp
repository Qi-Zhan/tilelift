#include <hip/hip_runtime.h>

#define TILE_WIDTH 16

#define II(n, c, h, w) ((n) * C * Hin * Win + (c) * Hin * Win + (h) * Win + w)
#define WI(n, c, h, w) ((n) * C * K * K + (c) * K * K + (h) * K + w)
#define OI(n, c, h, w) ((n) * M * Hout * Wout + (c) * Hout * Wout + (h) * Wout + w)

template <typename T>
__global__ void conv3d_s1(const T *__restrict__ X,
                          const T *__restrict__ W,
                          T *__restrict__ Y,
                          int C,
                          int M,
                          int K,
                          int Hin,
                          int Win,
                          int Hout,
                          int Wout,
                          int W_grid) {
  int n = blockIdx.x;
  int m = blockIdx.y;
  int h = blockIdx.z / W_grid * TILE_WIDTH + threadIdx.y;
  int w = blockIdx.z % W_grid * TILE_WIDTH + threadIdx.x;
  if (h < Hout && w < Wout) {
    T s = 0;
    for (int c = 0; c < C; ++c) {
      for (int p = 0; p < K; ++p) {
        for (int q = 0; q < K; ++q) {
          s += X[II(n, c, h + p, w + q)] * W[WI(m, c, p, q)];
        }
      }
    }
    Y[OI(n, m, h, w)] = s;
  }
}

extern "C" void launch_hecbench_master_convolution3d_s1_f32(
    const float *X,
    const float *W,
    float *Y,
    int N,
    int C,
    int M,
    int Win,
    int Hin,
    int K) {
  int Hout = Hin - K + 1;
  int Wout = Win - K + 1;
  int W_grid = (Wout + TILE_WIDTH - 1) / TILE_WIDTH;
  int H_grid = (Hout + TILE_WIDTH - 1) / TILE_WIDTH;
  int Z = H_grid * W_grid;
  dim3 grid(N, M, Z);
  dim3 block(TILE_WIDTH, TILE_WIDTH, 1);
  conv3d_s1<float><<<grid, block>>>(
      X, W, Y, C, M, K, Hin, Win, Hout, Wout, W_grid);
}
