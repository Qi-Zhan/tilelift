import torch
import triton
import triton.language as tl


@triton.jit
def launch_hecbench_master_f8cast_intrinsic_e4m3_f32_u8_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < arg2
    values = tl.load(arg1 + offsets, mask=mask, other=0.0)
    tl.store(arg0 + offsets, values.to(tl.float8e4nv), mask=mask)


def launch_hecbench_master_f8cast_intrinsic_e4m3_f32_u8(arg0, arg1, arg2):
    arg0_fp8 = arg0.view(torch.float8_e4m3fn)
    grid = (triton.cdiv(arg2, 256),)
    launch_hecbench_master_f8cast_intrinsic_e4m3_f32_u8_kernel[grid](arg0_fp8, arg1, arg2, BLOCK=256)


def run(*args):
    args = list(args)
    args[0] = args[0].view(torch.float8_e4m3fn)
    return launch_hecbench_master_f8cast_intrinsic_e4m3_f32_u8(*args)
