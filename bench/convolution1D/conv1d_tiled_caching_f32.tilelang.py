import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 1024
    v1 = T.truncdiv(arg3, v0)
    v2 = T.cast(v1, T.int32)
    with T.Kernel(v2, threads=1024) as block_x:
        v3 = True
        v4 = -1
        v5 = 1024
        v6 = 1024
        v7 = 1
        v8 = 2
        v9 = 0.0
        v10 = False
        v11 = block_x
        v12 = T.cast(v11, T.int32)
        v13 = T.cast(arg3, T.int32)
        v14 = T.truncdiv(arg4, v8)
        v15 = T.cast(v14, T.int32)
        v16 = T.cast(arg4, T.int32)
        v17 = v11 * v6
        v18 = v11 + v7
        v19 = v18 * v6
        v22 = T.alloc_fragment((1024,), T.float32)
        for i0 in T.Parallel(1024):
            v22[i0] = (0.0)
        for v21 in T.serial(0, v16):
            v23 = T.cast(v21, T.int32)
            v24 = v12 * v5
            v25 = v13 + v15
            v27 = v15 * v4
            # v28 = ptr(arg0, _43)
            # v29 = ptr(arg2, v21)
            for i0 in T.Parallel(1024):
                v22[i0] = (T.if_then_else((((v15) <= (((0 + i0) + (v21)) + (v24))) & ((((0 + i0) + (v21)) + (v24)) < (v25))), (T.if_then_else((T.if_then_else(((v15) <= ((0 + i0) + (v21))), (((((T.cast((0 + i0), T.int32)) + (v17)) - (v14)) + (v23)) < (v19)), (False))), (v22[i0] + ((T.if_then_else(((((v15) <= (((0 + i0) + (v21)) + (v24))) & ((((0 + i0) + (v21)) + (v24)) < (v25))) & (T.if_then_else(((v15) <= ((0 + i0) + (v21))), (((((T.cast((0 + i0), T.int32)) + (v17)) - (v14)) + (v23)) < (v19)), (False)))), arg0[((((0 + i0) + (v21)) + (v24)) + (v27))], 0)) * (T.if_then_else(((((v15) <= (((0 + i0) + (v21)) + (v24))) & ((((0 + i0) + (v21)) + (v24)) < (v25))) & (T.if_then_else(((v15) <= ((0 + i0) + (v21))), (((((T.cast((0 + i0), T.int32)) + (v17)) - (v14)) + (v23)) < (v19)), (False)))), arg2[v21], 0)))), (v22[i0] + ((T.if_then_else(((((v15) <= (((0 + i0) + (v21)) + (v24))) & ((((0 + i0) + (v21)) + (v24)) < (v25))) & ((T.if_then_else(((v15) <= ((0 + i0) + (v21))), (((((T.cast((0 + i0), T.int32)) + (v17)) - (v14)) + (v23)) < (v19)), (False))) != (True))), arg0[((((0 + i0) + (v21)) + (v24)) + (v27))], 0)) * (T.if_then_else(((((v15) <= (((0 + i0) + (v21)) + (v24))) & ((((0 + i0) + (v21)) + (v24)) < (v25))) & ((T.if_then_else(((v15) <= ((0 + i0) + (v21))), (((((T.cast((0 + i0), T.int32)) + (v17)) - (v14)) + (v23)) < (v19)), (False))) != (True))), arg2[v21], 0)))))), v22[i0]))
        v32 = v12 * v5
        # v33 = ptr(arg1, _19)
        T.copy(v22, arg1[v32:v32 + 1024])

_compiled_launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32
    if _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32 is None:
        _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32 = tilelang.compile(launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(*args)

