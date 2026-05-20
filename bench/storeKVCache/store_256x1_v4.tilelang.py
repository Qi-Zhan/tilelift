import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D4_0 = T.dynamic("D4_0")
D5_0 = T.dynamic("D5_0")

@T.prim_func
def launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32(arg0: T.Tensor((D0_0,), T.int64), arg1: T.Tensor((D1_0,), T.int64), arg2: T.Tensor((D2_0,), T.int32), arg3: T.int64, arg4: T.Tensor((D4_0,), T.int64), arg5: T.Tensor((D5_0,), T.int64), arg6: T.int64, arg7: T.int64, arg8: T.int64):
    v0 = 7
    v1 = 8
    v2 = arg3 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 0
        v6 = -8
        v7 = 32
        v8 = -1
        v9 = 256
        v10 = 32
        v11 = 128
        v12 = 4
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = T.cast(arg3, T.int32)
        v16 = T.cast(arg8, T.int32)
        v17 = v13 * v9
        v20 = v14 * v6
        # v23 = ptr(arg2, _28)
        v24 = T.alloc_fragment((256,), T.int32)
        for i0 in T.Parallel(256):
            if (((((T.truncdiv(((0 + i0) * (-1)), (32))) + (v20)) + (v15)) + (-1)) >= (0)):
                v24[i0] = arg2[(T.cast((T.truncdiv(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.int32))]
            else:
                v24[i0] = 0
        for v26 in T.serial(0, v16):
            v27 = T.cast(v26, T.int64)
            v28 = v27 * v11
            # v29 = ptr(arg4, _50)
            # v30 = ptr(arg0, _57)
            for i0, i1 in T.Parallel(256, 4):
                if (((((((T.truncdiv(((0 + i0) * (-1)), (32))) + (v20)) + (v15)) + (-1)) >= (0)))):
                    arg0[(((((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v24[i0], T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg6)), T.int32)) + (T.cast((((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (4)) + (v28)), T.int32))))) + (((0 + i1))))] = (T.if_then_else((((((((T.truncdiv(((0 + i0) * (-1)), (32))) + (v20)) + (v15)) + (-1)) >= (0)))), arg4[(((((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncdiv(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg7)), T.int32)) + (T.cast((((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (4)) + (v28)), T.int32))))) + (((0 + i1))))], 0))
            # v31 = ptr(arg5, _50)
            # v32 = ptr(arg1, _57)
            for i0, i1 in T.Parallel(256, 4):
                if (((((((T.truncdiv(((0 + i0) * (-1)), (32))) + (v20)) + (v15)) + (-1)) >= (0)))):
                    arg1[(((((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v24[i0], T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg6)), T.int32)) + (T.cast((((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (4)) + (v28)), T.int32))))) + (((0 + i1))))] = (T.if_then_else((((((((T.truncdiv(((0 + i0) * (-1)), (32))) + (v20)) + (v15)) + (-1)) >= (0)))), arg5[(((((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncdiv(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg7)), T.int32)) + (T.cast((((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod(((v17) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (4)) + (v28)), T.int32))))) + (((0 + i1))))], 0))

_compiled_launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32 = None
def run(*args):
    global _compiled_launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32
    if _compiled_launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32 is None:
        _compiled_launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32 = tilelang.compile(launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32(*args)

