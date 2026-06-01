#include <hip/hip_runtime.h>
#include <math.h>

typedef float DTYPE;

__global__ void
maxpool3d(
  const DTYPE* i_img,
        DTYPE* o_img,
  const int Hstride,
  const int Vstride,
  const int pool_width,
  const int pool_height,
  const int i_img_count,
  const int i_img_width,
  const int i_img_height,
  const int o_img_width,
  const int o_img_height )
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int z = blockIdx.z * blockDim.z + threadIdx.z;
  if (x >= o_img_width || y >= o_img_height || z >= i_img_count)
    return;

  const int xidx = Hstride * x;
  const int yidx = Vstride * y;
  DTYPE maxval = (DTYPE)0;

  for (int r = 0; r < pool_height; r++)
  {
    const int idxIntmp = ((z * i_img_height + yidx + r) * i_img_width) + xidx;
    for(int c = 0; c < pool_width; c++)
    {
      const int idxIn = idxIntmp + c;
      maxval = fmaxf(maxval, i_img[idxIn]);
    }
  }
  o_img[(((z * o_img_height) + y) * o_img_width) + x] = maxval;
}

extern "C" void launch_hecbench_maxpool3d(
    const DTYPE* i_img,
    DTYPE* o_img,
    int i_img_width,
    int i_img_height,
    int i_img_count,
    int repeat) {
  (void)repeat;
  const int Hstride = 2;
  const int Vstride = 2;
  const int o_img_width = i_img_width / Hstride;
  const int o_img_height = i_img_height / Vstride;

  dim3 block_dim(8, 8, 4);
  dim3 grid_dim((o_img_width + 7) / 8, (o_img_height + 7) / 8, (i_img_count + 3) / 4);

  const int pool_width = Hstride;
  const int pool_height = Vstride;

  maxpool3d<<<grid_dim, block_dim>>>(
      i_img,
      o_img,
      Hstride,
      Vstride,
      pool_width,
      pool_height,
      i_img_count,
      i_img_width,
      i_img_height,
      o_img_width,
      o_img_height);
}
