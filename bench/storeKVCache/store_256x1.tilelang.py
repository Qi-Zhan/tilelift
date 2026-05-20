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
def launch_hecbench_master_store_kv_cache_256x1_u64_i32(arg0: T.Tensor((D0_0,), T.int64), arg1: T.Tensor((D1_0,), T.int64), arg2: T.Tensor((D2_0,), T.int32), arg3: T.int64, arg4: T.Tensor((D4_0,), T.int64), arg5: T.Tensor((D5_0,), T.int64), arg6: T.int64, arg7: T.int64, arg8: T.int64):
    v0 = 8
    v1 = 7
    v2 = arg3 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.reinterpret(T.cast(v3, T.uint32), T.int32)
    v5 = T.cast(v4, T.int32)
    with T.Kernel(v5, threads=256) as block_x:
        v6 = 8
        v7 = -8
        v8 = 256
        v9 = 32
        v10 = 32
        v11 = 32
        v12 = -1
        v13 = -32
        v14 = 0
        v15 = block_x
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(arg3, T.int32)
        v18 = T.cast(arg8, T.int32)
        v19 = v15 * v8
        v24 = v16 * v7
        v25 = v24 + v17
        v26 = v16 * v6
        # v27 = ptr(arg2, _36)
        v28 = T.alloc_fragment((256,), T.int32)
        for i0 in T.Parallel(256):
            if (((((T.truncdiv((0 + i0), (32))) * (-1)) + (v25)) + (-1)) >= (0)):
                v28[i0] = arg2[((T.truncdiv((0 + i0), (32))) + (v26))]
            else:
                v28[i0] = 0
        for v30 in T.serial(0, v18):
            v31 = T.cast(v30, T.int64)
            v32 = v31 * v9
            v33 = v30 * v11
            # v34 = ptr(arg4, _55)
            # v35 = ptr(arg0, _58)
            for i0 in T.Parallel(256):
                if (((((T.truncdiv((0 + i0), (32))) * (-1)) + (v25)) + (-1)) >= (0)):
                    arg0[((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod(((v19) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) + (v32)), T.int32)) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v28[i0], T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg6)), T.int32)))] = (T.if_then_else((((((T.truncdiv((0 + i0), (32))) * (-1)) + (v25)) + (-1)) >= (0)), arg4[((((v33) + (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32))) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg7)), T.int32))) + ((T.if_then_else(((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)) < (0)), ((-1) - (T.truncdiv((T.if_then_else(((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)) < (0)), ((-1) - (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32))), (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)))), (32)))), (T.truncdiv((T.if_then_else(((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)) < (0)), ((-1) - (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32))), (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)))), (32))))) * (-32)))], 0))
            # v36 = ptr(arg5, _55)
            # v37 = ptr(arg1, _58)
            for i0 in T.Parallel(256):
                if (((((T.truncdiv((0 + i0), (32))) * (-1)) + (v25)) + (-1)) >= (0)):
                    arg1[((T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncmod(((v19) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) + (v32)), T.int32)) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v28[i0], T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg6)), T.int32)))] = (T.if_then_else((((((T.truncdiv((0 + i0), (32))) * (-1)) + (v25)) + (-1)) >= (0)), arg5[((((v33) + (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32))) + (T.cast(((T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (32))), T.uint32), T.int32), T.uint32), T.int32), T.int64)) * (arg7)), T.int32))) + ((T.if_then_else(((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)) < (0)), ((-1) - (T.truncdiv((T.if_then_else(((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)) < (0)), ((-1) - (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32))), (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)))), (32)))), (T.truncdiv((T.if_then_else(((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)) < (0)), ((-1) - (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32))), (T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)))), (32))))) * (-32)))], 0))

_compiled_launch_hecbench_master_store_kv_cache_256x1_u64_i32 = None
def run(*args):
    global _compiled_launch_hecbench_master_store_kv_cache_256x1_u64_i32
    if _compiled_launch_hecbench_master_store_kv_cache_256x1_u64_i32 is None:
        _compiled_launch_hecbench_master_store_kv_cache_256x1_u64_i32 = tilelang.compile(launch_hecbench_master_store_kv_cache_256x1_u64_i32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_store_kv_cache_256x1_u64_i32(*args)

