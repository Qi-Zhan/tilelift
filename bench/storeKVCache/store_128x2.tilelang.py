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
def launch_hecbench_master_store_kv_cache_128x2_u64_i32(arg0: T.Tensor((D0_0,), T.int64), arg1: T.Tensor((D1_0,), T.int64), arg2: T.Tensor((D2_0,), T.int32), arg3: T.int64, arg4: T.Tensor((D4_0,), T.int64), arg5: T.Tensor((D5_0,), T.int64), arg6: T.int64, arg7: T.int64, arg8: T.int64):
    v0 = 7
    v1 = 8
    v2 = arg3 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = True
        v6 = 32
        v7 = 16
        v8 = 256
        v9 = 16
        v10 = block_x
        v11 = T.cast(arg3, T.int32)
        v12 = T.cast(arg8, T.int32)
        v13 = v10 * v8
        # v16 = ptr(arg2, _10)
        v17 = T.alloc_fragment((256,), T.int32)
        for i0 in T.Parallel(256):
            if ((T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.int32)) < (v11)):
                v17[i0] = arg2[(T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.int32))]
            else:
                v17[i0] = 0
        for v18 in T.serial(0, v12):
            v19 = T.cast(v18, T.int64)
            v20 = v19 * v9
            # v21 = ptr(arg4, _33)
            # v22 = ptr(arg0, _34)
            for i0 in T.Parallel(256):
                if (((T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.int32)) < (v11)) & ((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))) < (16))):
                    arg0[((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v17[i0], T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg6)), T.int32)) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))), (16))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) + (v20)), T.int32)))] = (T.if_then_else((((T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.int32)) < (v11)) & ((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))) < (16))), arg4[((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg7)), T.int32)) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))), (16))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) + (v20)), T.int32)))], 0))
            # v24 = ptr(arg5, _33)
            # v25 = ptr(arg1, _34)
            for i0 in T.Parallel(256):
                if (((T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.int32)) < (v11)) & (((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))) < (16)) != (True))):
                    arg1[((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v17[i0], T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg6)), T.int32)) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))), (16))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) + (v20)), T.int32)))] = (T.if_then_else((((T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.int32)) < (v11)) & (((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))) < (16)) != (True))), arg5[((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncdiv(((v13) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg7)), T.int32)) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod((T.truncmod(((v13) + (T.cast((0 + i0), T.int32))), (32))), (16))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) + (v20)), T.int32)))], 0))

_compiled_launch_hecbench_master_store_kv_cache_128x2_u64_i32 = None
def run(*args):
    global _compiled_launch_hecbench_master_store_kv_cache_128x2_u64_i32
    if _compiled_launch_hecbench_master_store_kv_cache_128x2_u64_i32 is None:
        _compiled_launch_hecbench_master_store_kv_cache_128x2_u64_i32 = tilelang.compile(launch_hecbench_master_store_kv_cache_128x2_u64_i32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_store_kv_cache_128x2_u64_i32(*args)

