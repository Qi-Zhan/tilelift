from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

torch = None

BACKENDS = ("triton", "tilelang")
RED = "\033[31m"
RESET = "\033[0m"


@dataclass(frozen=True)
class ImplConfig:
    name: str
    cuda_source: Path
    launch_symbol: str
    abi: str
    dtype: str
    output_dtype: str
    sizes: list[dict[str, int]] | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CaseConfig:
    root: Path
    name: str
    category: str
    driver_artifact: Path
    atol: float
    rtol: float
    sizes: list[dict[str, int]]
    warmup: int
    iters: int
    implementations: list[ImplConfig]


@dataclass(frozen=True)
class LoadedDriver:
    module: Any
    build_cuda_wrapper_source: Callable[[CaseConfig, ImplConfig], str]
    create_case_state: Callable[[CaseConfig, ImplConfig, dict[str, int]], Any]
    baseline_plan: Callable[[CaseConfig, ImplConfig, Any, Any], tuple[Callable[[], Any], torch.Tensor]]


@dataclass(frozen=True)
class BackendArtifact:
    path: Path
    runner: Callable[..., Any]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def red(text: str) -> str:
    return f"{RED}{text}{RESET}"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def parse_sizes(raw_sizes: Any, owner: str) -> list[dict[str, int]]:
    if not isinstance(raw_sizes, list) or not raw_sizes:
        raise ValueError(f"{owner} must provide a non-empty sizes list")
    sizes = []
    for entry in raw_sizes:
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"{owner} has an invalid size entry: {entry!r}")
        sizes.append({key: int(value) for key, value in entry.items()})
    return sizes


def load_case(case_dir: Path) -> CaseConfig:
    data = json.loads((case_dir / "case.json").read_text())
    case_sizes = parse_sizes(data["sizes"], f"{case_dir / 'case.json'} case") if "sizes" in data else []

    implementations = []
    for impl in data["implementations"]:
        impl_sizes = (
            parse_sizes(impl["sizes"], f"{case_dir / 'case.json'} implementation {impl['name']}")
            if "sizes" in impl
            else None
        )
        if not case_sizes and impl_sizes is None:
            raise ValueError(f"{case_dir / 'case.json'} implementation {impl['name']} must provide sizes")
        implementations.append(
            ImplConfig(
                name=impl["name"],
                cuda_source=case_dir / impl["cuda"],
                launch_symbol=impl["launch_symbol"],
                abi=impl["abi"],
                dtype=impl["dtype"],
                output_dtype=impl.get("output_dtype", impl["dtype"]),
                sizes=impl_sizes,
                metadata=dict(impl),
            )
        )

    return CaseConfig(
        root=case_dir,
        name=data["case"]["name"],
        category=data["case"]["category"],
        driver_artifact=case_dir / data.get("driver", "driver.py"),
        atol=float(data["correctness"]["atol"]),
        rtol=float(data["correctness"]["rtol"]),
        sizes=case_sizes,
        warmup=int(data["perf"]["warmup"]),
        iters=int(data["perf"]["iters"]),
        implementations=implementations,
    )


def discover_cases(path: Path) -> list[Path]:
    if (path / "case.json").exists():
        return [path]
    return sorted(p.parent for p in path.rglob("case.json"))


def load_python_artifact(module_name: str, artifact: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, artifact)
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to create module spec for artifact: {artifact}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_case_driver(cfg: CaseConfig) -> LoadedDriver:
    module_name = f"tilelift_driver_{cfg.name}_{hashlib.sha1(str(cfg.root).encode()).hexdigest()[:8]}"
    module = load_python_artifact(module_name, cfg.driver_artifact)

    def require(name: str) -> Callable[..., Any]:
        value = getattr(module, name, None)
        if not callable(value):
            raise AttributeError(f"{cfg.driver_artifact} is missing callable {name}")
        return value

    return LoadedDriver(
        module=module,
        build_cuda_wrapper_source=require("build_cuda_wrapper_source"),
        create_case_state=require("create_case_state"),
        baseline_plan=require("baseline_plan"),
    )


def build_cuda_baseline(cfg: CaseConfig, impl: ImplConfig, driver: LoadedDriver) -> Any:
    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module
    if "load" not in globals():
        from torch.utils.cpp_extension import load as cpp_extension_load

        globals()["load"] = cpp_extension_load

    build_dir = cfg.root / ".cache"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / "lock"
    while lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age > 600:
            lock_path.unlink()
            break
        log(f"[cuda-lock] {cfg.name}/{impl.name} waiting age={age:.1f}s path={lock_path}")
        time.sleep(5)

    wrapper = build_dir / f"binding_{impl.name}.cpp"
    wrapper_source = driver.build_cuda_wrapper_source(cfg, impl)
    wrapper.write_text(wrapper_source)
    digest = hashlib.sha1(
        (str(impl.cuda_source) + "\n" + impl.launch_symbol + "\n" + wrapper_source).encode()
    ).hexdigest()[:10]
    module_name = f"tilelift_bench_{cfg.name}_{impl.name}_{digest}"
    sources = [str(impl.cuda_source)]
    if wrapper_source.strip():
        sources.append(str(wrapper))

    return load(
        name=module_name,
        sources=sources,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
        ],
        extra_cflags=["-std=c++17"],
        build_directory=str(build_dir),
        verbose=False,
    )


def torch_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "int32":
        return torch.int32
    if name == "int8":
        return torch.int8
    raise NotImplementedError(f"unsupported dtype: {name}")


def max_abs_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    actual_f = actual.to(torch.float64)
    expected_f = expected.to(torch.float64)
    diff = (actual_f - expected_f).abs()
    max_abs = diff.max().item()
    denom = expected_f.abs().clamp_min(1e-12)
    max_rel = torch.nan_to_num(diff / denom, nan=0.0, posinf=float("inf"), neginf=0.0).max().item()
    return max_abs, max_rel


def benchmark_cuda(fn: Callable[[], Any], warmup: int, iters: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_interleaved(
    fns: list[tuple[str, Callable[[], Any]]],
    warmup: int,
    iters: int,
    repeat: int,
) -> dict[str, float]:
    repeat = max(1, repeat)
    for _, fn in fns:
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {name: [] for name, _ in fns}
    for round_idx in range(repeat):
        order = fns if round_idx % 2 == 0 else list(reversed(fns))
        for name, fn in order:
            samples[name].append(benchmark_cuda(fn, 0, iters))

    return {
        name: sorted(values)[len(values) // 2]
        for name, values in samples.items()
    }


def artifact_path(cfg: CaseConfig, impl: ImplConfig, backend: str) -> Path:
    return cfg.root / f"{impl.name}.{backend}.py"


def find_backend_artifact(cfg: CaseConfig, impl: ImplConfig, backend: str) -> BackendArtifact | None:
    artifact = artifact_path(cfg, impl, backend)
    if not artifact.exists():
        return None

    module_id = hashlib.sha1(str(artifact).encode()).hexdigest()[:10]
    module = load_python_artifact(f"tilelift_{backend}_{cfg.name}_{impl.name}_{module_id}", artifact)
    for name in ("run", impl.launch_symbol):
        runner = getattr(module, name, None)
        if callable(runner):
            return BackendArtifact(path=artifact, runner=runner)

    launchers = [
        getattr(module, name)
        for name in dir(module)
        if name.startswith("launch_") and not name.endswith("_kernel") and callable(getattr(module, name))
    ]
    if len(launchers) == 1:
        return BackendArtifact(path=artifact, runner=launchers[0])
    raise AttributeError(f"{artifact} must define run, {impl.launch_symbol}, or one public launch_* wrapper")


def make_backend_plan(
    cfg: CaseConfig,
    impl: ImplConfig,
    driver: LoadedDriver,
    runner: Callable[..., Any],
    state: Any,
) -> tuple[Callable[[], Any], torch.Tensor]:
    out_dtype = torch_dtype(impl.output_dtype)
    abi = impl.abi

    if abi == "binary_elementwise_f32_n":
        out = torch.empty_like(state["a"])
        return lambda: runner(state["a"], state["b"], out, state["a"].numel()), out
    if abi == "unary_elementwise_float32_n":
        out = torch.empty_like(state["x"])
        return lambda: runner(state["x"], out, state["x"].numel()), out
    if abi == "softmax_f32_per_token":
        out = torch.empty_like(state["x"])
        return lambda: runner(state["x"], out, state["x"].size(0), state["x"].size(1)), out
    if abi in ("sgemm_f32_mnk", "hgemm_f16_mnk"):
        out = torch.empty((state["a"].size(0), state["b"].size(1)), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["a"], state["b"], out, state["a"].size(0), state["b"].size(1), state["a"].size(1)), out
    if abi in ("sgemv_f32_mk", "hgemv_f16_mk"):
        out = torch.empty((state["a"].size(0), 1), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["a"], state["x"], out, state["a"].size(0), state["a"].size(1)), out
    if abi in ("mat_transpose_f32_2d", "mat_transpose_i32_2d"):
        out = torch.empty((state["x"].size(1), state["x"].size(0)), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["x"], out, state["x"].size(0), state["x"].size(1)), out
    if abi == "rms_norm_f32":
        out = torch.empty_like(state["x"])
        scale = getattr(driver.module, "SCALE")
        return lambda: runner(state["x"], out, float(scale), state["x"].size(0), state["x"].size(1)), out
    if abi == "layer_norm_f32":
        out = torch.empty_like(state["x"])
        scale = getattr(driver.module, "SCALE")
        bias = getattr(driver.module, "BIAS")
        return lambda: runner(state["x"], out, float(scale), float(bias), state["x"].size(0), state["x"].size(1)), out
    if abi == "reduce_sum_f32":
        out = torch.empty((1,), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["x"], out, state["x"].numel()), out
    if abi == "dot_product_f32":
        out = torch.empty((1,), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["a"], state["b"], out, state["a"].numel()), out
    if abi == "embedding_i32_f32":
        out = torch.empty((state["idx"].numel(), state["weight"].size(1)), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["idx"], state["weight"], out, state["idx"].numel(), state["weight"].size(1)), out
    if abi == "histogram_i32":
        out = torch.empty((state["bins"],), dtype=out_dtype, device="cuda").contiguous()
        return lambda: runner(state["x"], out, state["x"].numel(), out.numel()), out
    if abi == "rope_f32":
        out = torch.empty_like(state["x"])
        return lambda: runner(state["x"], out, state["x"].size(0), state["x"].size(1)), out

    raise NotImplementedError(f"unsupported benchmark ABI: {abi}")


def run_impl(
    cfg: CaseConfig,
    impl: ImplConfig,
    driver: LoadedDriver,
    backend: str,
    backend_artifact: BackendArtifact | None,
    cuda_lib: Any | None,
    repeat: int,
) -> dict[str, Any]:
    if backend_artifact is None:
        return {
            "implementation": impl.name,
            "backend": backend,
            "status": "missing",
            "artifact": str(artifact_path(cfg, impl, backend)),
            "results": [],
        }

    if cuda_lib is None:
        try:
            cuda_lib = build_cuda_baseline(cfg, impl, driver)
        except Exception as exc:
            return {
                "implementation": impl.name,
                "backend": backend,
                "status": "cuda_build_failed",
                "artifact": str(backend_artifact.path),
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "results": [],
            }

    results = []
    for size in impl.sizes or cfg.sizes:
        log(f"[run] {cfg.name}/{impl.name} [{backend}] {_format_size(size)}")
        try:
            state = driver.create_case_state(cfg, impl, size)
            cuda_fn, expected = driver.baseline_plan(cfg, impl, cuda_lib, state)
            cuda_fn()
            torch.cuda.synchronize()

            backend_fn, out = make_backend_plan(cfg, impl, driver, backend_artifact.runner, state)
            maybe_out = backend_fn()
            torch.cuda.synchronize()
            actual = maybe_out if isinstance(maybe_out, torch.Tensor) else out
            max_abs, max_rel = max_abs_rel_err(actual, expected)
            correct = max_abs <= cfg.atol or max_rel <= cfg.rtol
            timings = benchmark_interleaved(
                [("cuda", cuda_fn), (backend, backend_fn)],
                cfg.warmup,
                cfg.iters,
                repeat,
            )
            cuda_ms = timings["cuda"]
            backend_ms = timings[backend]
            speedup = cuda_ms / backend_ms if backend_ms > 0 else 0.0
            results.append(
                {
                    "size": size,
                    "status": "ok",
                    "correct": correct,
                    "max_abs_err": max_abs,
                    "max_rel_err": max_rel,
                    "cuda_ms": cuda_ms,
                    "backend_ms": backend_ms,
                    "speedup_vs_cuda": speedup,
                }
            )
            correct_text = "correct=True" if correct else red("correct=False")
            log(f"[ok] {cfg.name}/{impl.name} [{backend}] {correct_text} speedup={speedup:.3f}x")
        except Exception as exc:
            results.append({"size": size, "status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
            log(f"[fail] {cfg.name}/{impl.name} [{backend}] {exc}")

    status = "ok" if all(item["status"] == "ok" for item in results) else "failed"
    return {
        "implementation": impl.name,
        "backend": backend,
        "status": status,
        "artifact": str(backend_artifact.path),
        "results": results,
    }


def run_case(cfg: CaseConfig, backends: list[str], only_impl: str | None, repeat: int) -> dict[str, Any]:
    log(f"[case] {cfg.name}")
    driver = load_case_driver(cfg)
    implementations = []
    for impl in cfg.implementations:
        if only_impl is not None and impl.name != only_impl:
            continue

        artifacts = {backend: find_backend_artifact(cfg, impl, backend) for backend in backends}
        cuda_lib = None
        if any(artifact is not None for artifact in artifacts.values()):
            log(f"[cuda] {cfg.name}/{impl.name}")
            try:
                cuda_lib = build_cuda_baseline(cfg, impl, driver)
            except Exception as exc:
                for backend in backends:
                    artifact = artifacts[backend]
                    implementations.append(
                        {
                            "implementation": impl.name,
                            "backend": backend,
                            "status": "missing" if artifact is None else "cuda_build_failed",
                            "artifact": str(artifact_path(cfg, impl, backend) if artifact is None else artifact.path),
                            "error": "" if artifact is None else str(exc),
                            "traceback": "" if artifact is None else traceback.format_exc(),
                            "results": [],
                        }
                    )
                continue

        for backend in backends:
            implementations.append(run_impl(cfg, impl, driver, backend, artifacts[backend], cuda_lib, repeat))

    return {"case": cfg.name, "category": cfg.category, "implementations": implementations}


def empty_backend_summary() -> dict[str, Any]:
    return {
        "num_implementations": 0,
        "num_missing": 0,
        "num_failed": 0,
        "num_size_points": 0,
        "num_correct": 0,
        "num_perf_results": 0,
        "geomean_speedup": None,
        "_log_speedup_sum": 0.0,
    }


def finish_backend_summary(summary: dict[str, Any]) -> dict[str, Any]:
    count = summary["num_perf_results"]
    if count > 0:
        summary["geomean_speedup"] = math.exp(summary["_log_speedup_sum"] / count)
    del summary["_log_speedup_sum"]
    return summary


def summarize_reports(reports: list[dict[str, Any]], backends: list[str]) -> dict[str, Any]:
    by_backend = {backend: empty_backend_summary() for backend in backends}
    best_points: dict[tuple[str, str, str], float] = {}
    best_correct: dict[tuple[str, str, str], bool] = {}

    for report in reports:
        for impl in report["implementations"]:
            backend = impl.get("backend", "")
            if backend not in by_backend:
                by_backend[backend] = empty_backend_summary()
            summary = by_backend[backend]
            summary["num_implementations"] += 1
            if impl["status"] == "missing":
                summary["num_missing"] += 1
            if impl["status"] not in ("ok", "missing"):
                summary["num_failed"] += 1
            for item in impl["results"]:
                summary["num_size_points"] += 1
                if item["status"] != "ok":
                    summary["num_failed"] += 1
                    continue
                if item["correct"]:
                    summary["num_correct"] += 1
                speedup = item["speedup_vs_cuda"]
                if speedup > 0:
                    summary["num_perf_results"] += 1
                    summary["_log_speedup_sum"] += math.log(speedup)
                if is_correct_perf_result(item):
                    key = (
                        report["case"],
                        impl["implementation"],
                        json.dumps(item["size"], sort_keys=True),
                    )
                    best_points[key] = max(best_points.get(key, 0.0), speedup)
                    best_correct[key] = True

    by_backend = {
        backend: finish_backend_summary(summary)
        for backend, summary in by_backend.items()
    }
    best = {
        "num_implementations": sum(
            len({impl["implementation"] for impl in report["implementations"]})
            for report in reports
        ),
        "num_missing": 0,
        "num_failed": 0,
        "num_size_points": len(best_points),
        "num_correct": sum(1 for value in best_correct.values() if value),
        "num_perf_results": len(best_points),
        "geomean_speedup": (
            math.exp(sum(math.log(v) for v in best_points.values()) / len(best_points))
            if best_points
            else None
        ),
    }
    by_backend["best"] = best
    return {
        "num_cases": len(reports),
        "num_implementations": best["num_implementations"],
        "backends": backends,
        "by_backend": by_backend,
        "best": best,
        "geomean_speedup": best["geomean_speedup"],
    }


def is_correct_perf_result(item: dict[str, Any]) -> bool:
    return item.get("status") == "ok" and item.get("correct") is True and item.get("speedup_vs_cuda", 0.0) > 0


def _format_size(size: dict[str, int]) -> str:
    return ", ".join(f"{key}={value}" for key, value in size.items())


def print_report(reports: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    for report in reports:
        print(f"case: {report['case']} ({report['category']})")
        for impl in report["implementations"]:
            print(f"implementation: {impl['implementation']} [{impl['backend']}]")
            print(f"  artifact: {impl['artifact']}")
            if impl["status"] == "missing":
                print("  status: missing")
                continue
            if impl["status"] == "cuda_build_failed":
                print(f"  status: cuda_build_failed error={impl['error']}")
                continue
            for item in impl["results"]:
                print(f"- {_format_size(item['size'])}")
                if item["status"] != "ok":
                    print(f"  status={item['status']} error={item['error']}")
                    continue
                correct_text = "correct=True" if item["correct"] else red("correct=False")
                print(
                    f"  {correct_text} "
                    f"max_abs_err={item['max_abs_err']:.6e} "
                    f"max_rel_err={item['max_rel_err']:.6e} "
                    f"cuda={item['cuda_ms']:.6f} ms "
                    f"{impl['backend']}={item['backend_ms']:.6f} ms "
                    f"speedup={item['speedup_vs_cuda']:.3f}x"
                )
        print()

    print("summary:")
    for backend, item in summary["by_backend"].items():
        geomean = item["geomean_speedup"]
        geomean_text = f"{geomean:.3f}x" if geomean is not None else "n/a"
        print(
            f"  backend={backend} implementations={item['num_implementations']} "
            f"missing={item['num_missing']} failed={item['num_failed']} "
            f"size_points={item['num_size_points']} correct={item['num_correct']} "
            f"perf_results={item['num_perf_results']} geomean_speedup={geomean_text}"
        )
    best_geomean = summary["best"]["geomean_speedup"]
    best_text = f"{best_geomean:.3f}x" if best_geomean is not None else "n/a"
    print(
        f"  cases={summary['num_cases']} "
        f"implementations={summary['num_implementations']} "
        f"best_size_points={summary['best']['num_size_points']} "
        f"best_correct={summary['best']['num_correct']} "
        f"best_perf_results={summary['best']['num_perf_results']} "
        f"best_geomean_speedup={best_text}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run correctness and timing for generated bench artifacts.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("bench/cases"))
    parser.add_argument("--impl", help="only run one implementation name")
    parser.add_argument("--backend", choices=(*BACKENDS, "all"), default="triton")
    parser.add_argument("--repeat", type=int, default=3, help="interleaved timing repeats; use 1 for a faster run")
    parser.add_argument("--json", action="store_true", help="write JSON report to stdout")
    parser.add_argument("--report", type=Path, help="also write JSON report to this path")
    args = parser.parse_args()

    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module
    torch.set_grad_enabled(False)

    path = resolve_path(args.path)
    backends = list(BACKENDS) if args.backend == "all" else [args.backend]
    reports = []

    stdout = sys.stdout
    redirect = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with redirect:
        for case_dir in discover_cases(path):
            reports.append(run_case(load_case(case_dir), backends, args.impl, args.repeat))
        summary = summarize_reports(reports, backends)

    payload = {"reports": reports, "summary": summary}
    if args.report:
        report_path = resolve_path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, indent=2) + "\n")
    if args.json:
        print(json.dumps(payload, indent=2), file=stdout)
    else:
        print_report(reports, summary)


if __name__ == "__main__":
    main()
