import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_moe_sum_vec4_topk4_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = T.cast(arg3, T.int32)
    with T.Kernel(v0, threads=1024) as block_x:
        v1 = 3
        v2 = 2
        v3 = 1
        v4 = 4096
        v5 = 12288
        v6 = 4
        v7 = 12288
        v8 = 3072
        v9 = 1024
        v10 = 4
        v11 = 3
        v12 = 2
        v13 = 1
        v14 = 0.0
        v15 = block_x
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(T.cast(T.reinterpret(T.cast(v15, T.uint32), T.int32), T.uint32), T.uint64)
        v18 = v17 * v7
        for v19 in T.serial(0, 3):
            v20 = v19 * v9
            v23 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v23[i0] = (0.0)
            for v22 in T.serial(0, 4):
                v24 = T.cast(v22, T.int32)
                v25 = v24 * v8
                v26 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v25, T.uint32), T.int32), T.uint32), T.int32), T.int64)
                v27 = v18 + v26
                # v29 = ptr(arg1, _41)
                for i0 in T.Parallel(1024):
                    v23[i0] = (v23[i0] + (arg1[(T.cast((((v27) + (T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.cast(((0 + i0) + (v20)), T.int32)), T.uint32), T.int32), T.uint32), T.int32), T.int64))) * (4)), T.int32))]))
            v31 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v31[i0] = (0.0)
            for v30 in T.serial(0, 4):
                v32 = T.cast(v30, T.int32)
                v33 = v32 * v8
                v34 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v33, T.uint32), T.int32), T.uint32), T.int32), T.int64)
                v35 = v18 + v34
                # v38 = ptr(arg1, _43)
                for i0 in T.Parallel(1024):
                    v31[i0] = (v31[i0] + (arg1[(T.cast(((((v35) + (T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.cast(((0 + i0) + (v20)), T.int32)), T.uint32), T.int32), T.uint32), T.int32), T.int64))) * (4)) + (1)), T.int32))]))
            v40 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v40[i0] = (0.0)
            for v39 in T.serial(0, 4):
                v41 = T.cast(v39, T.int32)
                v42 = v41 * v8
                v43 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v42, T.uint32), T.int32), T.uint32), T.int32), T.int64)
                v44 = v18 + v43
                # v47 = ptr(arg1, _43)
                for i0 in T.Parallel(1024):
                    v40[i0] = (v40[i0] + (arg1[(T.cast(((((v44) + (T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.cast(((0 + i0) + (v20)), T.int32)), T.uint32), T.int32), T.uint32), T.int32), T.int64))) * (4)) + (2)), T.int32))]))
            v49 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v49[i0] = (0.0)
            for v48 in T.serial(0, 4):
                v50 = T.cast(v48, T.int32)
                v51 = v50 * v8
                v52 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v51, T.uint32), T.int32), T.uint32), T.int32), T.int64)
                v53 = v18 + v52
                # v56 = ptr(arg1, _43)
                for i0 in T.Parallel(1024):
                    v49[i0] = (v49[i0] + (arg1[(T.cast(((((v53) + (T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.cast(((0 + i0) + (v20)), T.int32)), T.uint32), T.int32), T.uint32), T.int32), T.int64))) * (4)) + (3)), T.int32))]))
            v58 = v16 * v5
            v59 = v19 * v4
            # v60 = ptr(arg0, _22)
            for i0 in T.Parallel(1024):
                arg0[((((0 + i0) * (4)) + (v58)) + (v59))] = v23[i0]
            # v62 = ptr(arg0, _25)
            for i0 in T.Parallel(1024):
                arg0[(((((0 + i0) * (4)) + (v58)) + (v59)) + (1))] = v31[i0]
            # v64 = ptr(arg0, _28)
            for i0 in T.Parallel(1024):
                arg0[(((((0 + i0) * (4)) + (v58)) + (v59)) + (2))] = v40[i0]
            # v66 = ptr(arg0, _31)
            for i0 in T.Parallel(1024):
                arg0[(((((0 + i0) * (4)) + (v58)) + (v59)) + (3))] = v49[i0]

_compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32
    if _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 is None:
        _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 = tilelang.compile(launch_hecbench_master_moe_sum_vec4_topk4_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32(*args)

