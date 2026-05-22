import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")
D5_0 = T.dynamic("D5_0")
D6_0 = T.dynamic("D6_0")
D7_0 = T.dynamic("D7_0")
D8_0 = T.dynamic("D8_0")

@T.prim_func
def launch_hecbench_master_tensorT_transpose(arg0: T.Tensor((D0_0,), T.int32), arg1: T.Tensor((D1_0,), T.int32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.int32), arg5: T.Tensor((D5_0,), T.int32), arg6: T.Tensor((D6_0,), T.int32), arg7: T.Tensor((D7_0,), T.float64), arg8: T.Tensor((D8_0,), T.float64)):
    with T.Kernel(34200, threads=256) as block_x:
        v0 = 23
        v1 = 0
        v2 = 5863
        v3 = 34200
        v4 = 256
        v5 = 1
        v6 = 0
        v7 = 5863
        v8 = 3
        v9 = block_x
        v10 = T.cast(v9, T.int32)
        v11 = T.alloc_shared((5900,), T.float64)
        for v12 in T.serial(v10, v3, v3):
            v13 = v12 - v10
            v14 = v13 // v3
            v15 = v14 * v3
            v16 = v10 + v15
            v17 = T.cast(v16, T.int32)
            v18 = v17 * v2
            for v19 in T.serial(v1, v0, v5):
                v20 = v19 * v4
                # v23 = ptr(arg7, _25)
                # v24 = ptr(v11, _21)
                for i0 in T.Parallel(256):
                    if (((0 + i0) + (v20)) < (5863)):
                        v11[((0 + i0) + (((v20) // (256)) * (256)))] = (T.if_then_else((((0 + i0) + (v20)) < (5863)), arg7[(T.cast(((T.cast(((0 + i0) + (((v20) // (256)) * (256))), T.int32)) + (v18)), T.int32))], 0))
            v27 = T.alloc_fragment((256,), T.int32)
            for i0 in T.Parallel(256):
                v27[i0] = (0)
            v28 = T.alloc_fragment((256,), T.int32)
            for i0 in T.Parallel(256):
                v28[i0] = (v17)
            for v26 in T.serial(v1, v8, v5):
                # v29 = ptr(arg2, v26)
                v30 = arg2[v26]
                # v31 = ptr(arg4, v26)
                v32 = arg4[v26]
                # v33 = ptr(arg0, v26)
                v34 = arg0[v26]
                for i0 in T.Parallel(256):
                    v27[i0] = (v27[i0] + ((v32) * (v28[i0] - ((T.cast(((T.cast(v28[i0], T.float32)) * (v30)), T.int32)) * (v34)))))
                for i0 in T.Parallel(256):
                    v28[i0] = (T.cast(((T.cast(v28[i0], T.float32)) * (v30)), T.int32))
            for v35 in T.serial(v1, v0, v5):
                v36 = v35 * v4
                v40 = T.alloc_fragment((256,), T.int32)
                for i0 in T.Parallel(256):
                    v40[i0] = (0)
                v41 = T.alloc_fragment((256,), T.int32)
                for i0 in T.Parallel(256):
                    v41[i0] = (0)
                v42 = T.alloc_fragment((256,), T.int32)
                for i0 in T.Parallel(256):
                    v42[i0] = (T.cast(((0 + i0) + (((v36) // (256)) * (256))), T.int32))
                for v39 in T.serial(v1, v8, v5):
                    # v43 = ptr(arg3, v39)
                    # v45 = ptr(arg1, v39)
                    # v47 = ptr(arg6, v39)
                    # v49 = ptr(arg5, v39)
                    for i0 in T.Parallel(256):
                        v40[i0] = (T.if_then_else((((0 + i0) + (v36)) < (5863)), (v40[i0] + ((T.if_then_else((((0 + i0) + (v36)) < (5863)), arg5[v39], 0)) * (v42[i0] - ((T.cast(((T.cast(v42[i0], T.float32)) * (T.if_then_else((((0 + i0) + (v36)) < (5863)), arg3[v39], 0))), T.int32)) * (T.if_then_else((((0 + i0) + (v36)) < (5863)), arg1[v39], 0)))))), v40[i0]))
                    for i0 in T.Parallel(256):
                        v41[i0] = (T.if_then_else((((0 + i0) + (v36)) < (5863)), (v41[i0] + ((T.if_then_else((((0 + i0) + (v36)) < (5863)), arg6[v39], 0)) * (v42[i0] - ((T.cast(((T.cast(v42[i0], T.float32)) * (T.if_then_else((((0 + i0) + (v36)) < (5863)), arg3[v39], 0))), T.int32)) * (T.if_then_else((((0 + i0) + (v36)) < (5863)), arg1[v39], 0)))))), v41[i0]))
                    for i0 in T.Parallel(256):
                        v42[i0] = (T.if_then_else((((0 + i0) + (v36)) < (5863)), (T.cast(((T.cast(v42[i0], T.float32)) * (T.if_then_else((((0 + i0) + (v36)) < (5863)), arg3[v39], 0))), T.int32)), v42[i0]))
                # v51 = ptr(v11, _26)
                # v52 = ptr(arg8, _25)
                for i0 in T.Parallel(256):
                    if (((0 + i0) + (v36)) < (5863)):
                        arg8[(T.cast((v27[i0] + v41[i0]), T.int32))] = (T.if_then_else((((0 + i0) + (v36)) < (5863)), v11[(T.cast(v40[i0], T.int32))], 0))

_compiled_launch_hecbench_master_tensorT_transpose = None
def run(*args):
    global _compiled_launch_hecbench_master_tensorT_transpose
    if _compiled_launch_hecbench_master_tensorT_transpose is None:
        _compiled_launch_hecbench_master_tensorT_transpose = tilelang.compile(launch_hecbench_master_tensorT_transpose, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_tensorT_transpose(*args)

