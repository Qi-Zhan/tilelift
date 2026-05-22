# TileLift

TileLift is an MLIR-based lowering and code-generation project for CUDA-style
kernels.

## Environment

Use the project virtual environment for Python tooling and CMake. Do not rely on
the system `cmake` binary.

```bash
uv sync --group dev
```

The local Polygeist/LLVM build is expected under:

```text
.cache/polygeist/Polygeist
.cache/polygeist/llvm-build-main
```

`CMakeLists.txt` uses that location by default through `POLYGEIST_ROOT_DIR`. If
the Polygeist build lives somewhere else, pass explicit paths at configure time:

```bash
.venv/bin/cmake -S . -B build \
  -DPOLYGEIST_ROOT_DIR=/path/to/polygeist-root \
  -DLLVM_DIR=/path/to/llvm-build-main/lib/cmake/llvm \
  -DMLIR_DIR=/path/to/llvm-build-main/lib/cmake/mlir
```

## Configure And Build

For the normal local checkout:

```bash
.venv/bin/cmake -S . -B build \
  -DLLVM_DIR="$PWD/.cache/polygeist/llvm-build-main/lib/cmake/llvm" \
  -DMLIR_DIR="$PWD/.cache/polygeist/llvm-build-main/lib/cmake/mlir"

.venv/bin/cmake --build build -j"$(nproc)"
```

The main binary is:

```bash
build/tilelift-opt
```

## Benchmark Artifacts

The benchmark suite lives in [`bench/`](bench/). Each case directory contains a
`case.json` plus the source and generated artifacts for the kernels in that
case.

Regenerate generated artifacts:

```bash
uv run python scripts/generate_artifacts.py bench --backend all --keep-going
```

Check generated artifacts against the checked-in files without overwriting them:

```bash
uv run python scripts/check_generated_artifacts.py bench --backend all \
  --keep-going --diff
```

For one implementation:

```bash
uv run python scripts/generate_artifacts.py bench/moe-sum \
  --impl sum_vec4_topk4 --backend all
```

## Benchmarks

Use `/tmp` for temporary CUDA/Triton/TileLang build products on this machine.

Fast correctness and timing smoke test:

```bash
TMPDIR=/tmp uv run python scripts/run_bench.py bench --backend all --repeat 1
```

Fuller benchmark report:

```bash
TMPDIR=/tmp uv run python scripts/run_bench.py bench --backend all --repeat 3 \
  --json --report report.json
```

For one implementation:

```bash
TMPDIR=/tmp uv run python scripts/run_bench.py bench/moe-sum \
  --impl sum_vec4_topk4 --backend all --repeat 1
```

Historical benchmark measurements are stored in
[`bench/benchmark_results.json`](bench/benchmark_results.json).

## Tests

Run all lit tests:

```bash
uv run lit -sv build/tests
```

The CMake test target is also available after configuring:

```bash
.venv/bin/cmake --build build --target check-tilelift
```

## Notes

- `bench/README.md` contains the detailed migration and benchmark status.
- The benchmark runner compares CUDA baseline output against Triton and
  TileLang backends when artifacts are present.
- Some cases are intentionally incomplete or unsupported; the case metadata
  records that status explicitly.
