import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_dwconv_k3_rawptr_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32, arg6: T.int32, arg7: T.int32):
    v0 = 255
    v1 = 256
    v2 = arg4 * arg5
    v3 = v2 * arg6
    v4 = v3 * arg7
    v5 = v4 + v0
    v6 = T.truncdiv(v5, v1)
    v7 = T.cast(v6, T.int32)
    with T.Kernel(v7, threads=256) as block_x:
        v8 = 8
        v9 = 7
        v10 = 6
        v11 = 5
        v12 = 4
        v13 = 3
        v14 = 2
        v15 = 1
        v16 = 9
        v17 = 256
        v18 = 1
        v19 = 0
        v20 = 1.0
        v21 = 0.0
        v22 = -1
        v23 = 256
        v24 = block_x
        v25 = T.cast(v24, T.int32)
        v26 = T.cast(arg5, T.int32)
        v27 = T.cast(arg6, T.int32)
        v28 = T.cast(arg7, T.int32)
        v29 = arg4 * arg5
        v30 = v29 * arg6
        v31 = v30 * arg7
        v32 = T.cast(v31, T.int32)
        v33 = arg6 + v22
        v34 = arg7 + v22
        v35 = v24 * v23
        v39 = v25 * v17
        # v40 = ptr(arg2, _63)
        v43 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v43[i0] = T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) >= (0)), (1.0), (0.0))
        # v45 = ptr(arg1, _74)
        # v46 = ptr(arg0, _79)
        # v48 = ptr(arg1, _86)
        # v49 = ptr(arg0, _90)
        v50 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v50[i0] = T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), (1.0), (0.0))
        # v52 = ptr(arg1, _98)
        # v53 = ptr(arg0, _102)
        # v55 = ptr(arg1, _108)
        # v56 = ptr(arg0, _113)
        # v58 = ptr(arg1, _119)
        # v59 = ptr(arg0, _128)
        # v61 = ptr(arg1, _134)
        # v62 = ptr(arg0, _138)
        # v64 = ptr(arg1, _145)
        # v65 = ptr(arg0, _150)
        # v67 = ptr(arg1, _157)
        # v68 = ptr(arg0, _161)
        # v70 = ptr(arg1, _168)
        # v71 = ptr(arg0, _172)
        # v72 = ptr(arg3, _57)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0):
                arg3[((0 + i0) + (v39))] = ((((((((((T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg2[(T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26)))], 0)) + (((T.if_then_else(((((0 + i0) + (v25) * 256) // (v28)) % (v27) - 1 >= 0), v43[i0], (0.0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) < (0)), (0), (((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) < (0)), (0), ((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) >= (0)), (1.0), (0.0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (1))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) < (0)), (0), (((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)))) * (arg7)), T.int32))) + (T.cast((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))), T.int32)))], 0)))) + (((T.if_then_else(((((0 + i0) + (v25) * 256) // (v28)) % (v27) - 1 >= 0), v50[i0], (0.0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (2))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) < (0)), (0), (((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), ((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)), (v34))), T.int32)))], 0)))) + ((v43[i0] * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (3))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) < (0)), (0), ((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)))), T.int32)))], 0)))) + ((T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (4))], 0)) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.truncmod(((0 + i0) + (v39)), (v28))) + ((T.truncmod((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))) * (v28))) + (((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))) * (v27)) * (v28)))], 0)))) + ((v50[i0] * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (5))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), ((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)), (v34))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), v43[i0], (0.0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (6))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)), (v33))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) < (0)), (0), ((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (1.0), (0.0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (7))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)), (v33))) * (arg7)), T.int32))) + (T.cast((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), v50[i0], (0.0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v39)), (v28))), (v27))), (v26))) * (9)) + (8))], 0))) * (T.if_then_else((-(0 + i0) - (v25) * 256 + (v32) - 1 >= 0), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)), (v33))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), ((((v35) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v35) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)), (v34))), T.int32)))], 0))))

_compiled_launch_hecbench_master_dwconv_k3_rawptr_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_dwconv_k3_rawptr_f32
    if _compiled_launch_hecbench_master_dwconv_k3_rawptr_f32 is None:
        _compiled_launch_hecbench_master_dwconv_k3_rawptr_f32 = tilelang.compile(launch_hecbench_master_dwconv_k3_rawptr_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_dwconv_k3_rawptr_f32(*args)

