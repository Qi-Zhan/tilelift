# TileLift

TileLift lifts CUDA tensor kernels from structured SIMT MLIR to tile-level
programs and emits Triton and TileLang implementations. This repository contains
the lifting implementation, checked-in generated artifacts, and benchmark
runners for reproducing correctness and performance results.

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
- Python dependencies from this repository:

```bash
uv sync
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

- An AMD GPU supported by ROCm.
- A ROCm-enabled PyTorch environment.
- HIP compiler support for building PyTorch HIP extensions.
- Python dependencies from this repository:

```bash
uv sync
```

Run a fuller AMD measurement and save a JSON report:

```bash
uv run python scripts/run_bench_amd.py bench-amd \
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

### Lifting Requirements

- Python dependencies and development tools from this repository:

```bash
uv sync --group dev
```

- A C++17 compiler.
- Z3 headers and library visible to CMake.
- A compatible Polygeist/LLVM/MLIR build.

By default, `CMakeLists.txt` expects:

```text
.cache/polygeist/Polygeist
.cache/polygeist/llvm-build-main
```

If Polygeist and LLVM live elsewhere, pass explicit paths during CMake
configuration.

### Configure and Build TileLift

Use the CMake installed in the project virtual environment.

```bash
.venv/bin/cmake -S . -B build \
  -DLLVM_DIR="$PWD/.cache/polygeist/llvm-build-main/lib/cmake/llvm" \
  -DMLIR_DIR="$PWD/.cache/polygeist/llvm-build-main/lib/cmake/mlir"

.venv/bin/cmake --build build -j"$(nproc)"
```

With a non-default Polygeist location:

```bash
.venv/bin/cmake -S . -B build \
  -DPOLYGEIST_ROOT_DIR=/path/to/polygeist-root \
  -DLLVM_DIR=/path/to/llvm-build-main/lib/cmake/llvm \
  -DMLIR_DIR=/path/to/llvm-build-main/lib/cmake/mlir
```

The main binary is:

```bash
build/tilelift-opt
```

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

