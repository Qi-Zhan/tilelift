# HECBench-New Migration Rules

This directory is migrated one kernel/variant at a time. Keep the runner
generic: adding a case must not require adding Python branches keyed by
implementation name or ABI.

1. Track cases by distinct CUDA kernel, not just by source directory.
   A single HECBench directory can benchmark several kernels. Record exactly
   which CUDA kernel is migrated and which CUDA kernels remain pending. Do not
   count cuBLAS/cuBLASLt/library-backed paths or reference-only implementations
   as migration targets.

## Library-Only Exclusions

These paths are not migration targets because the measured implementation is a
vendor/library API rather than a user CUDA kernel body. Replacing them with a
handwritten kernel would change the benchmark target.

- `norm2`: cuBLAS Snrm2.
- `scan3`: Thrust/CUB scan.
- `sddmm-batch`: cuSPARSE batched SDDMM.
- `segment-reduce`: Thrust reduce_by_key.
- `spmm`: cuSPARSE SpGEMM.
- `f16sp/cublas_dot`: cuBLAS dot comparison path.

`wmma` is also excluded from migration. It benchmarks CUDA WMMA fragment
intrinsics (`nvcuda::wmma`, `mma_sync`, `load_matrix_sync`,
`store_matrix_sync`); rewriting it as ordinary matmul would change the
benchmark target.

2. `case.json` is the execution source.
   Argument order, tensor dtype, tensor shape, scalar parameters, CUDA source,
   and launch symbol must be described in `case.json`. `run_bench.py` should
   only interpret this metadata.

3. Do not add ABI dispatch.
   Do not add `impl.name`, `impl.abi`, or similar case-specific branches to
   `run_bench.py`. If a new case cannot run from metadata, extend the metadata
   schema deliberately instead of adding a special case.

4. Every tensor argument needs a shape.
   Tensor entries in `cuda_signature` must include `shape`, for example
   `["M * N"]` or `["batch_size * seq_len * hidden_dim"]`.
   Non-random input requirements, such as a unique index permutation, should be
   encoded as tensor `init` metadata rather than by adding case-name branches to
   the runner.

5. Mutable tensor arguments are results.
   Tensor arguments whose `c_type` is not `const ...` are treated as outputs or
   in-place outputs. The runner compares every mutable tensor between CUDA and
   the generated backend; multi-output kernels are only correct when all mutable
   tensors pass the configured tolerance.

6. Use the upstream benchmark size by default.
   For each migrated kernel, derive `sizes` from the upstream `Makefile` and
   `main.cu` benchmark path, not from an older reduced `case.json` entry. If the
   upstream benchmark sweeps several sizes, use the largest measured size unless
   the user explicitly asks for the whole sweep. If the upstream `main.cu`
   computes shape parameters indirectly, reproduce that computation exactly.
   Do not specialize runtime-only dimensions just to make a case easier. If a
   dimension is naturally compile-time, such as a hidden dimension required by
   the generated IR, record that decision explicitly.

7. Keep the migration table current.
   `README.md` must show migrated CUDA kernels, pending CUDA kernels, missing
   artifacts, and cases whose speedups are not comparable to the optimized
   upstream kernel. Library-backed paths and reference-only implementations can
   be mentioned as excluded context, but they should not appear as pending
   migration work.

8. Correctness comes before performance.
   A migrated case should pass `run_bench` correctness before its speedup is
   treated as meaningful. Cases that fail CPUify, fail frontend extraction, or
   lack generated artifacts should be recorded as pending or missing.

9. Migrate in small steps.
   Add one case or one small coherent group at a time. After each step, update
   the table and run `run_bench` for the affected case.
