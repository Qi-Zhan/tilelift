from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import run_bench

MAX_WORKER_STDERR = 12000
_TILELANG_AMD_INTRINSICS_PATCHED = False


def compact_worker_stderr(stderr: str) -> str:
    if len(stderr) <= MAX_WORKER_STDERR:
        return stderr
    half = MAX_WORKER_STDERR // 2
    omitted = len(stderr) - (half * 2)
    return (
        stderr[:half]
        + f"\n\n... omitted {omitted} bytes of worker stderr ...\n\n"
        + stderr[-half:]
    )


def patch_tilelang_amd_intrinsics() -> None:
    global _TILELANG_AMD_INTRINSICS_PATCHED
    if _TILELANG_AMD_INTRINSICS_PATCHED:
        return
    try:
        import tilelang.language as T
    except Exception:
        return

    def reciprocal(x: Any) -> Any:
        return 1.0 / x

    def portable_abs(x: Any) -> Any:
        return T.if_then_else(x < 0, -x, x)

    # These generated artifacts use CUDA-flavored intrinsics that TileLang 0.1.10
    # leaves unresolved on HIP. Rewrite them to generic TIR expressions before
    # the @T.prim_func bodies are imported and lowered.
    T.__exp = T.exp
    T.__exp10 = T.exp10
    T.ieee_frcp = reciprocal
    T.abs = portable_abs
    T.fabs = portable_abs
    _TILELANG_AMD_INTRINSICS_PATCHED = True


def hip_data_ptr_expr(name: str, dtype: str) -> str:
    if dtype == "float32":
        return f"{name}.data_ptr<float>()"
    if dtype == "float64":
        return f"{name}.data_ptr<double>()"
    if dtype == "float16":
        return f"reinterpret_cast<half *>({name}.data_ptr<at::Half>())"
    if dtype == "bfloat16":
        return f"reinterpret_cast<hip_bfloat16 *>({name}.data_ptr<at::BFloat16>())"
    if dtype == "int32":
        return f"{name}.data_ptr<int>()"
    if dtype == "int64":
        return f"{name}.data_ptr<int64_t>()"
    if dtype == "int8":
        return f"{name}.data_ptr<int8_t>()"
    if dtype == "uint8":
        return f"{name}.data_ptr<uint8_t>()"
    if dtype == "uint64":
        return f"{name}.data_ptr<uint64_t>()"
    raise NotImplementedError(f"unsupported dtype: {dtype}")


def hip_c_type(c_type: Any) -> str:
    return str(c_type).replace("__nv_bfloat16", "hip_bfloat16")


def hip_wrapper_includes(dtypes: set[str], c_types: set[str]) -> str:
    lines = ["#include <torch/extension.h>"]
    if "float16" in dtypes or any("half" in c_type for c_type in c_types):
        lines.insert(0, "#include <hip/hip_fp16.h>")
    if "bfloat16" in dtypes or any("bfloat16" in c_type for c_type in c_types):
        lines.insert(0, "#include <hip/hip_bfloat16.h>")
    if any(
        token in c_type
        for c_type in c_types
        for token in ("uint64_t", "int64_t", "uint32_t", "int32_t", "uint8_t", "int8_t")
    ):
        lines.insert(0, "#include <stdint.h>")
    return "\n".join(lines)


def build_hip_wrapper_source(impl: run_bench.ImplConfig) -> str:
    signature = run_bench.cuda_signature(impl)
    tensor_args = [arg for arg in signature if arg.get("kind") == "tensor"]
    c_types = {hip_c_type(arg["c_type"]) for arg in signature}
    dtypes = {str(arg["dtype"]) for arg in tensor_args}

    extern_args = ", ".join(f"{hip_c_type(arg['c_type'])} {arg['name']}" for arg in signature)
    py_args = ", ".join(
        f"{'torch::Tensor' if arg.get('kind') == 'tensor' else hip_c_type(arg['c_type'])} {arg['name']}"
        for arg in signature
        if arg.get("kind") in ("tensor", "scalar")
    )
    checks = []
    call_args = []

    for arg in signature:
        name = str(arg["name"])
        kind = arg.get("kind")
        if kind == "tensor":
            dtype = str(arg["dtype"])
            checks.append(f'TORCH_CHECK({name}.is_cuda(), "{name} must be CUDA/HIP");')
            checks.append(f'TORCH_CHECK({name}.scalar_type() == {run_bench.torch_check(dtype)}, "{name} dtype mismatch");')
            checks.append(f'TORCH_CHECK({name}.is_contiguous(), "{name} must be contiguous");')
            call_args.append(hip_data_ptr_expr(name, dtype))
        elif kind == "numel":
            tensor = str(arg["tensor"])
            call_args.append(f"static_cast<{hip_c_type(arg['c_type'])}>({tensor}.numel())")
        elif kind == "scalar":
            call_args.append(name)
        else:
            raise NotImplementedError(f"unsupported cuda_signature kind: {kind}")

    return f"""
{hip_wrapper_includes(dtypes, c_types)}

extern "C" void {impl.launch_symbol}({extern_args});

static void run({py_args}) {{
  {' '.join(checks)}
  {impl.launch_symbol}({', '.join(call_args)});
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
  m.def("run", &run);
}}
"""


def hip_source_for_extension(cfg: run_bench.CaseConfig, impl: run_bench.ImplConfig, build_dir: Path) -> Path:
    source = impl.cuda_source
    if source.suffix == ".hip":
        return source

    wrapper = build_dir / f"source_{impl.name}.hip"
    if wrapper.exists() or wrapper.is_symlink():
        wrapper.unlink()
    wrapper.write_text(f'#include "{source.resolve()}"\n')
    return wrapper


def build_hip_baseline(cfg: run_bench.CaseConfig, impl: run_bench.ImplConfig) -> Any:
    if run_bench.torch is None:
        import torch as torch_module

        run_bench.torch = torch_module
    if not hasattr(run_bench, "load"):
        from torch.utils.cpp_extension import load as cpp_extension_load

        run_bench.load = cpp_extension_load

    build_dir = cfg.root / ".cache-amd"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / "lock"
    while lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age > 600:
            lock_path.unlink()
            break
        run_bench.log(f"[hip-lock] {cfg.name}/{impl.name} waiting age={age:.1f}s path={lock_path}")
        time.sleep(5)

    wrapper = build_dir / f"binding_{impl.name}.cpp"
    wrapper_source = build_hip_wrapper_source(impl)
    wrapper.write_text(wrapper_source)
    hip_source = hip_source_for_extension(cfg, impl, build_dir)
    digest = hashlib.sha1(
        (str(impl.cuda_source) + "\n" + impl.launch_symbol + "\n" + wrapper_source).encode()
    ).hexdigest()[:10]
    module_name = run_bench.module_identifier(f"tilelift_amd_{cfg.name}_{impl.name}_{digest}")

    return run_bench.load(
        name=module_name,
        sources=[str(hip_source), str(wrapper)],
        extra_cuda_cflags=[
            "-O3",
            "-U__HIP_NO_HALF_OPERATORS__",
            "-U__HIP_NO_HALF_CONVERSIONS__",
            "-U__HIP_NO_HALF2_OPERATORS__",
            "-U__HIP_NO_BFLOAT16_CONVERSIONS__",
        ],
        extra_cflags=["-std=c++17"],
        build_directory=str(build_dir),
        verbose=False,
    )


def amd_artifact_path(cfg: run_bench.CaseConfig, impl: run_bench.ImplConfig, backend: str) -> Path:
    local = cfg.root / f"{impl.name}.{backend}.py"
    if local.exists():
        return local
    parts = list(cfg.root.parts)
    if "bench-amd" in parts:
        parts[parts.index("bench-amd")] = "bench"
        return Path(*parts) / f"{impl.name}.{backend}.py"
    return local


def find_amd_backend_artifact(
    cfg: run_bench.CaseConfig,
    impl: run_bench.ImplConfig,
    backend: str,
) -> run_bench.BackendArtifact | None:
    artifact = amd_artifact_path(cfg, impl, backend)
    if not artifact.exists():
        return None

    if backend == "tilelang":
        patch_tilelang_amd_intrinsics()

    module_id = hashlib.sha1(str(artifact).encode()).hexdigest()[:10]
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            module = run_bench.load_python_artifact(
                f"tilelift_amd_{backend}_{cfg.name}_{impl.name}_{module_id}",
                artifact,
            )
    except Exception as exc:
        message = f"failed to import backend artifact {artifact}: {exc}"
        captured = compact_worker_stderr(stdout.getvalue() + stderr.getvalue())
        if captured:
            message = f"{message}\n{captured}"

        def failed_runner(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError(message)

        return run_bench.BackendArtifact(path=artifact, runner=failed_runner)
    for name in ("run", impl.launch_symbol):
        runner = getattr(module, name, None)
        if callable(runner):
            return run_bench.BackendArtifact(path=artifact, runner=runner)

    launchers = [
        getattr(module, name)
        for name in dir(module)
        if name.startswith("launch_") and not name.endswith("_kernel") and callable(getattr(module, name))
    ]
    if len(launchers) == 1:
        return run_bench.BackendArtifact(path=artifact, runner=launchers[0])
    raise AttributeError(f"{artifact} must define run, {impl.launch_symbol}, or one public launch_* wrapper")


def run_amd_backend_subprocess(
    cfg: run_bench.CaseConfig,
    impl: run_bench.ImplConfig,
    backend: str,
    repeat: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(cfg.root),
        "--impl",
        impl.name,
        "--backend",
        backend,
        "--repeat",
        str(repeat),
        "--json",
        "--worker",
    ]
    completed = subprocess.run(
        cmd,
        cwd=str(run_bench.repo_root()),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    compact_stderr = compact_worker_stderr(completed.stderr)
    if compact_stderr:
        sys.stderr.write(compact_stderr)
        sys.stderr.flush()
    if completed.returncode != 0:
        return run_bench.failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_failed",
            f"worker exited with status {completed.returncode}",
            completed.stdout,
            compact_stderr,
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return run_bench.failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_json_failed",
            str(exc),
            completed.stdout,
            compact_stderr,
        )

    reports = payload.get("reports", [])
    if len(reports) != 1:
        return run_bench.failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_json_failed",
            f"expected one worker report, got {len(reports)}",
            completed.stdout,
            compact_stderr,
        )
    implementations = reports[0].get("implementations", [])
    if len(implementations) != 1:
        return run_bench.failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_json_failed",
            f"expected one worker implementation, got {len(implementations)}",
            completed.stdout,
            compact_stderr,
        )
    return implementations[0]


def patch_runner_for_amd() -> None:
    run_bench.build_cuda_baseline = build_hip_baseline
    run_bench.artifact_path = amd_artifact_path
    run_bench.find_backend_artifact = find_amd_backend_artifact
    run_bench.run_backend_subprocess = run_amd_backend_subprocess


def print_amd_report(reports: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    for report in reports:
        print(f"case: {report['case']} ({report['category']})")
        for impl in report["implementations"]:
            print(f"implementation: {impl['implementation']} [{impl['backend']}]")
            print(f"  artifact: {impl['artifact']}")
            if impl["status"] == "missing":
                print("  status: missing")
                continue
            if impl["status"] == "cuda_build_failed":
                print(f"  status: hip_build_failed error={impl['error']}")
                continue
            if impl["status"] != "ok" and not impl["results"]:
                print(f"  status: {impl['status']} error={impl.get('error', '')}")
                continue
            for item in impl["results"]:
                print(f"- {run_bench._format_size(item['size'])}")
                if item["status"] != "ok":
                    print(f"  status={item['status']} error={item['error']}")
                    continue
                correct_text = "correct=True" if item["correct"] else run_bench.red("correct=False")
                print(
                    f"  {correct_text} "
                    f"max_abs_err={item['max_abs_err']:.6e} "
                    f"max_rel_err={item['max_rel_err']:.6e} "
                    f"hip={item['cuda_ms']:.6f} ms "
                    f"{impl['backend']}={item['backend_ms']:.6f} ms "
                    f"speedup_vs_hip={item['speedup_vs_cuda']:.3f}x"
                )
                outputs = item.get("outputs", [])
                if len(outputs) > 1:
                    for output in outputs:
                        output_correct = "correct=True" if output["correct"] else run_bench.red("correct=False")
                        print(
                            f"  output {output['name']}: {output_correct} "
                            f"max_abs_err={output['max_abs_err']:.6e} "
                            f"max_rel_err={output['max_rel_err']:.6e}"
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
            f"perf_results={item['num_perf_results']} geomean_speedup_vs_hip={geomean_text}"
        )
    best_geomean = summary["best"]["geomean_speedup"]
    best_text = f"{best_geomean:.3f}x" if best_geomean is not None else "n/a"
    print(
        f"  cases={summary['num_cases']} "
        f"implementations={summary['num_implementations']} "
        f"best_size_points={summary['best']['num_size_points']} "
        f"best_correct={summary['best']['num_correct']} "
        f"best_perf_results={summary['best']['num_perf_results']} "
        f"best_geomean_speedup_vs_hip={best_text}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMD/HIP correctness and timing for generated bench artifacts.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("bench-amd"))
    parser.add_argument("--impl", help="only run one implementation name")
    parser.add_argument("--backend", choices=(*run_bench.BACKENDS, "all"), default="triton")
    parser.add_argument("--repeat", type=int, default=3, help="interleaved timing repeats; use 1 for a faster run")
    parser.add_argument("--json", action="store_true", help="write JSON report to stdout")
    parser.add_argument("--report", type=Path, help="also write JSON report to this path")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    patch_runner_for_amd()
    path = run_bench.resolve_path(args.path)
    backends = list(run_bench.BACKENDS) if args.backend == "all" else [args.backend]

    stdout = sys.stdout
    redirect = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with redirect:
        reports = run_bench.run_reports(path, backends, args.impl, args.repeat, args.worker)
        summary = run_bench.summarize_reports(reports, backends)

    payload = {"reports": reports, "summary": summary}
    if args.report:
        report_path = run_bench.resolve_path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, indent=2) + "\n")
    if args.json:
        print(json.dumps(payload, indent=2), file=stdout)
    else:
        print("AMD/HIP baseline runner. JSON keeps original cuda_ms/speedup_vs_cuda keys for compatibility.")
        print_amd_report(reports, summary)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
    except Exception:
        traceback.print_exc()
        raise
