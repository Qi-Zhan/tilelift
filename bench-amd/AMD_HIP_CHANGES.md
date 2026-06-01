# AMD/HIP Benchmark Changes

This note records the AMD/HIP-specific changes made for running the benchmark
suite on a ROCm PyTorch environment. Generated build artifacts under
`**/.cache-amd/` are not source changes and are intentionally not listed here.

## Runner

- Added `scripts/run_bench_amd.py`.
  - Uses the same benchmark flow as `scripts/run_bench.py`, but builds HIP
    baselines with the PyTorch ROCm extension path.
  - Uses `bench-amd/` as the HIP baseline source tree.
  - Loads Triton and TileLang artifacts from `bench-amd/` when present, falling
    back to the corresponding `bench/` artifact otherwise.
  - Keeps JSON compatibility with the CUDA runner by retaining fields such as
    `cuda_ms` and `speedup_vs_cuda`; in the AMD runner these mean HIP baseline
    time and speedup vs HIP.
  - Handles backend import/build failures as per-implementation failures, so a
    single bad artifact does not abort the full run.
  - Removes stale generated HIP source files before rewriting them, preventing
    old symlinks in `.cache-amd/` from corrupting real source files.
  - Normalizes bfloat16 wrapper types for HIP bindings, including
    `__nv_bfloat16` to `hip_bfloat16`.
  - Adds a TileLang AMD compatibility shim for missing intrinsic names:
    `tl.ieee_frcp`, `tl.__exp`, `tl.__exp10`, `tirx.fabs`, and `tirx.abs`.

## HIP Source Fixes

The following checked-in HIP sources or HIP headers were changed by hand.

- `bench-amd/attention/kernel2_block_reduce_f32.hip.cpp`
  - Replaced CUDA CUB usage with HIP CUB usage:
    `cub::BlockReduce` -> `hipcub::BlockReduce`.

- `bench-amd/softmax-online/online2_f32.hip.cpp`
  - Changed warp shuffle masks from 32-bit CUDA masks to 64-bit HIP masks:
    `0xFFFFFFFF` -> `0xFFFFFFFFFFFFFFFFull`.

- `bench-amd/attentionMergeState/merge_bf16.hip.cpp`
  - Added a HIP bfloat16 alias:
    `using hip_bfloat16 = __hip_bfloat16;`.

- `bench-amd/addBiasResidualLayerNorm/kernels.h`
  - Included `hip/hip_bf16.h`.
  - Added HIP aliases for CUDA bfloat16 names:
    `hip_bfloat16` and `__nv_bfloat162`.
  - Added a HIP implementation of `__float2bfloat162_rn(float)`.
  - Changed warp shuffle masks to 64-bit HIP masks.

- `bench-amd/reshapeKVCache/utils.h`
  - Added HIP aliases for CUDA-style bfloat16 and FP8 names.
  - Mapped CUDA FP8 constants/functions to HIP equivalents:
    `__NV_E4M3`, `__NV_SATFINITE`, and `__nv_cvt_float_to_fp8`.

- `bench-amd/hgemm/t_8x8_sliced_k16_f16x8_pack_dbuf_async.hip.cpp`
- `bench-amd/hgemm/t_8x8_sliced_k32_f16x8_pack_dbuf_async.hip.cpp`
- `bench-amd/hgemm/t_16x8_sliced_k32_f16x8_pack_dbuf_async.hip.cpp`
  - Replaced CUDA `cp.async`-based global-to-shared copies with regular HIP
    shared-memory stores.
  - Made CUDA async-copy helper macros no-ops on HIP so these baselines compile
    and can be timed on AMD.

- `bench-amd/convolutionDeformable/im2col_f32.hip.cpp`
  - Restored the source after a stale `.cache-amd` symlink had overwritten it.
  - The file now includes `hip/hip_runtime.h` and the migrated deformable im2col
    implementation source.

## Validation

Full benchmark command used:

```bash
PATH=/root/pytorch-rocm/bin:$PATH \
  python scripts/run_bench_amd.py bench-amd --backend all --repeat 3 \
  --report /root/tilelift-main/amd-report-repeat3.json
```

Repeat-3 result:

```text
Triton:   implementations=119 missing=21 failed=2  correct=92 perf=97 geomean=1.872x vs HIP
TileLang: implementations=119 missing=12 failed=32 correct=85 perf=90 geomean=0.922x vs HIP
Best:     implementations=119 correct=99 perf=99 geomean=1.868x vs HIP
```

Known remaining issues:

- Triton still fails on `convolutionDeformable/im2col_f32` with
  `PassManager::run failed`.
- Triton has incorrect results for `attentionMergeState` fp16/bf16,
  `quant_vllm` static scaled variants, and `softmax-online/online2_f32`.
- TileLang still has failures around SGEMM MFMA argument typing, `sliced_k`
  `num_warps=0`, deformable im2col generated variable `v34`, and
  `silu/forward2` unresolved `tirx.exp`.
