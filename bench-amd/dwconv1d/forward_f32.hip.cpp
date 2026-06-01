#include <hip/hip_runtime.h>

#define Tmax 768
#define BF 8

#define F4(A, B) ((float4 *)(A))[(B) >> 2]

template <typename F>
__global__ void kernel_forward(const F *__restrict__ const __w, const F *__restrict__ const __k, F *__restrict__ const x,
                               const F eps, const int B, const int C, const int T) {
  const int i = blockIdx.y;
  const int t = threadIdx.x << 2;
  const int ti = t + T * i;
  const int tj = T * (B * C) / BF;

  __shared__ F ww[Tmax];
  __shared__ F kk[Tmax * BF];
  F4(ww, t) = F4(__w, t + T * (i % C));

  #pragma unroll
  for (int j = 0; j < BF; j++) {
    F4(kk, t + Tmax * j) = F4(__k, ti + tj * j);
  }
  __syncthreads();

  float4 ss[BF];
  #pragma unroll
  for (int j = 0; j < BF; j++) {
    ss[j] = {eps, eps, eps, eps};
  }
  for (int u = 0; u <= t; u++) {
    const F *__restrict__ const w = ww + T - t + u - 4;
    #pragma unroll
    for (int j = 0; j < BF; j++) {
      float4 *__restrict__ const s = ss + j;
      const F k = kk[u + Tmax * j];
      s->x += w[3] * k;
      s->y += w[2] * k;
      s->z += w[1] * k;
      s->w += w[0] * k;
    }
  }
  #pragma unroll
  for (int j = 0; j < BF; j++) {
    float4 *__restrict__ const s = ss + j;
    const F *__restrict__ const w = ww + T - 3;
    const F *__restrict__ const k = kk + Tmax * j + t + 1;
    s->y += w[2] * k[0];
    s->z += w[1] * k[0];
    s->z += w[2] * k[1];
    s->w += w[0] * k[0];
    s->w += w[1] * k[1];
    s->w += w[2] * k[2];
    F4(x, ti + tj * j) = *s;
  }
}

extern "C" void launch_hecbench_master_dwconv1d_forward_f32(
    const float *w,
    const float *k,
    float *x,
    float eps,
    int B,
    int C,
    int T) {
  dim3 gridDim(1, B * C / BF);
  dim3 blockDim(T >> 2);
  kernel_forward<<<gridDim, blockDim>>>(w, k, x, eps, B, C, T);
}
