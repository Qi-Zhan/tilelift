# TileLift

TileLift is an MLIR-based lowering and code-generation project for CUDA-style
kernels.

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

## Benchmark Artifacts

The benchmark suite lives in [`bench/`](bench/). Each case directory contains a
`case.json` plus the source and generated artifacts for the kernels in that
case.

To run all available backends:

```bash
uv run python scripts/run_bench.py bench --backend all --repeat 3
```

To emit a JSON report:

```bash
uv run python scripts/run_bench.py bench --backend all --repeat 3 --json \
  --report benchmark_results.json
```

To regenerate generated artifacts:

```bash
uv run python scripts/generate_artifacts.py bench --backend all --keep-going --json
```

## Notes

- `bench/README.md` contains the detailed migration and benchmark status.
- The benchmark runner compares CUDA baseline output against Triton and
  TileLang backends when artifacts are present.
- Some cases are intentionally incomplete or unsupported; the case metadata
  records that status explicitly.
