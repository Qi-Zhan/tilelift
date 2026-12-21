# TileLift

TileLift lifts CUDA tensor kernels from structured SIMT MLIR to tile-level
programs and emits Triton and TileLang implementations. This repository contains
the lifting implementation, checked-in generated artifacts, and benchmark
runners for reproducing correctness and performance results.

The TileLift compiler and tools use the [MIT License](LICENSE).
Benchmark sources and their derivatives have [separate terms](THIRD_PARTY.md),
including GPLv3 for the LeetCUDA GEMM cases.

## Repository Layout

- `bench/`: NVIDIA benchmark suite. Each case contains `case.json`, CUDA
  baseline sources, MLIR input when available, lifted MLIR, and generated
  Triton/TileLang artifacts.
- `bench-amd/`: HIP baseline sources and metadata for AMD runs. The AMD runner
  uses local artifacts when present and otherwise falls back to `bench/`.
- `scripts/run_bench.py`: NVIDIA correctness and timing runner.
- `scripts/run_bench_amd.py`: AMD/HIP correctness and timing runner.
- `scripts/generate_artifacts.py`: regenerate lifted MLIR and backend Python
  artifacts from MLIR input.
- `scripts/check_generated_artifacts.py`: regenerate artifacts in a temporary
  directory and compare them against checked-in files.

## Workflow 1: Speed Tests

The speed-test workflow uses the generated `*.triton.py` and `*.tilelang.py`
artifacts already checked into `bench/` and `bench-amd/`. It does not require an
LLVM, MLIR, Polygeist, or TileLift build.

The performance evaluation has three hardware targets:

- NVIDIA A100: run the CUDA benchmark workflow on an A100 machine.
- NVIDIA H100: run the same CUDA benchmark workflow on an H100 machine.
- AMD MI300X: run the separate HIP benchmark workflow on an AMD/ROCm machine.

The AMD workflow is intentionally different from the NVIDIA workflow. It uses
HIP baseline sources from `bench-amd/`, builds baselines through the ROCm PyTorch
extension path, and compares generated Triton/TileLang artifacts against the HIP
baseline.

### NVIDIA A100/H100 Requirements

- A CUDA-capable NVIDIA GPU.
- CUDA toolkit and host compiler support for building PyTorch CUDA extensions.
- A CUDA-enabled PyTorch environment.
- The NVIDIA environment used Python 3.11, PyTorch 2.10.0 (CUDA 12.8),
  Triton 3.7.0, TileLang 0.1.9 and apache-tvm-ffi 0.1.10.

```bash
uv sync --frozen
```

Run a fuller measurement and save a JSON report:

```bash
uv run python scripts/run_bench.py bench --backend all --repeat 3 \
  --json --report nvidia-report.json
```

Run one case or implementation:

```bash
uv run python scripts/run_bench.py bench/moe-sum \
  --impl sum_vec4_topk4 --backend all --repeat 1
```

### AMD MI300X Requirements

Use a separate ROCm environment with HIP, PyTorch for ROCm, Triton, TileLang
and Ninja. The repository lockfile selects CUDA packages on Linux x86-64.
Point `ROCM_ENV` at the ROCm environment and run without syncing that lockfile:

```bash
uv run --no-project --python "$ROCM_ENV/bin/python" python -c 'import torch; assert torch.version.hip and torch.cuda.is_available()'
uv run --no-project --python "$ROCM_ENV/bin/python" python scripts/run_bench_amd.py bench-amd \
  --backend all --repeat 3 --json --report amd-report.json
```

### Reading Speed Results

Each runner builds the CUDA or HIP baseline for an implementation, imports the
generated Triton and/or TileLang artifact, checks correctness, and reports
timing relative to the baseline.

Important fields in the text or JSON output:

- `correct`: whether the generated backend output matches the baseline for that
  size point.
- `cuda_ms`: baseline time. In the AMD runner this is the HIP baseline time.
- `backend_ms`: Triton or TileLang time.
- `speedup_vs_cuda`: baseline time divided by backend time. In the AMD runner
  this is speedup over HIP.
- `num_missing`: implementations without an artifact for that backend.
- `num_failed`: backend import, compile, runtime, or correctness failures.
- `geomean_speedup`: geometric mean over correct performance results.
- `best`: summary using the faster correct backend when both are available.


## Workflow 2: Reproduce Lifting Artifacts

The lifting workflow rebuilds `tilelift-opt` and reruns the MLIR pipeline from
the checked-in `*.mlir` inputs. This workflow is only needed when reviewing the
lifting implementation or checking that generated artifacts match the committed
files.

### Build from the checked-in MLIR

Use Linux, a C++17 compiler, Git, uv and the Z3 development package
(`libz3-dev` on Ubuntu). The build uses Polygeist `77c04bb` and its
LLVM/MLIR submodule `26eb428` (LLVM 18.0.0git). The host-only build below
is sufficient for the supplied MLIR inputs. Run from the repository root.

```bash
uv sync --frozen --group dev
export PATH="$PWD/.venv/bin:$PATH"
P="$PWD/.cache/polygeist/Polygeist"
L="$PWD/.cache/polygeist/llvm-build-main"
git clone https://github.com/llvm/Polygeist.git "$P"
git -C "$P" checkout --detach 77c04bb2a7a2406ca9480bcc9e729b07d2c8d077
git -C "$P" submodule update --init --depth 1 llvm-project

cmake -S "$P/llvm-project/llvm" -B "$L" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_PROJECTS="clang;mlir" -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_EXTERNAL_PROJECTS=polygeist -DLLVM_EXTERNAL_POLYGEIST_SOURCE_DIR="$P"
cmake --build "$L" --target cgeist FileCheck -j 4

cmake -S . -B build -G Ninja \
  -DLLVM_DIR="$L/lib/cmake/llvm" -DMLIR_DIR="$L/lib/cmake/mlir"
cmake --build build --target tilelift-opt -j 4
build/tilelift-opt --version
```

If you already have this Polygeist build, set `L` to its LLVM build directory
and start at `cmake -S .`. For a different directory layout, also pass
`-DPOLYGEIST_SOURCE_DIR="$P" -DPOLYGEIST_BUILD_DIR="$L"` to that command.

### Regenerate Artifacts

Regenerate lifted MLIR and both backend artifacts for all cases:

```bash
uv run python scripts/generate_artifacts.py bench --backend all --keep-going
```

Save a machine-readable generation report:

```bash
uv run python scripts/generate_artifacts.py bench --backend all \
  --keep-going --json > artifact-generation.json
```

Regenerate one implementation:

```bash
uv run python scripts/generate_artifacts.py bench/moe-sum \
  --impl sum_vec4_topk4 --backend all
```

Generated files are written next to the case metadata:

- `<impl>.lift.mlir`
- `<impl>.triton.py`
- `<impl>.tilelang.py`

