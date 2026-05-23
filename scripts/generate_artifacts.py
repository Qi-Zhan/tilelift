from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


BACKENDS = ("triton", "tilelang")
DEFAULT_PIPELINE = "builtin.module(tilelift-pipeline)"


@dataclass(frozen=True)
class Impl:
    case_dir: Path
    output_dir: Path
    case_name: str
    name: str
    mlir: Path
    lifted_mlir: Path
    metadata: dict

    def backend_python(self, backend: str) -> Path:
        return self.output_dir / f"{self.name}.{backend}.py"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def discover_cases(path: Path) -> list[Path]:
    if (path / "case.json").exists():
        return [path]
    return sorted(p.parent for p in path.rglob("case.json"))


def discover_impls(path: Path, only_impl: str | None) -> list[Impl]:
    return discover_impls_with_output(path, only_impl)


def discover_impls_with_output(
    path: Path, only_impl: str | None, output_root: Path | None = None
) -> list[Impl]:
    impls: list[Impl] = []
    for case_dir in discover_cases(path):
        data = json.loads((case_dir / "case.json").read_text())
        case_name = data["case"]["name"]
        output_dir = (
            output_root / case_dir.relative_to(path) if output_root else case_dir
        )
        for impl in data["implementations"]:
            name = impl["name"]
            if only_impl is not None and name != only_impl:
                continue
            impls.append(
                Impl(
                    case_dir=case_dir,
                    output_dir=output_dir,
                    case_name=case_name,
                    name=name,
                    mlir=case_dir / f"{name}.mlir",
                    lifted_mlir=output_dir / f"{name}.lift.mlir",
                    metadata=impl,
                )
            )
    return impls


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def pipeline_candidates_for_impl(pipeline: str, impl: Impl) -> list[str]:
    if pipeline != DEFAULT_PIPELINE:
        return [pipeline]
    pipeline_options: list[str] = []
    launch_symbol = impl.metadata.get("launch_symbol")
    if launch_symbol:
        pipeline_options.append(f"extract-root={launch_symbol}")
    if "tile_dynamic_thread_bound" in impl.metadata:
        pipeline_options.append(
            f"dynamic-thread-bound={int(impl.metadata['tile_dynamic_thread_bound'])}"
        )
    if not pipeline_options:
        return [pipeline]
    rooted = f"builtin.module(tilelift-pipeline{{{' '.join(pipeline_options)}}})"
    return [rooted, pipeline]


def lower_to_tile_ir(opt: Path, impl: Impl, pipeline: str) -> dict:
    if not impl.mlir.exists():
        return {
            "case": impl.case_name,
            "implementation": impl.name,
            "status": "missing_mlir",
            "input": str(impl.mlir),
        }

    impl.output_dir.mkdir(parents=True, exist_ok=True)
    last_cmd: list[str] | None = None
    last_result: subprocess.CompletedProcess[str] | None = None
    for candidate in pipeline_candidates_for_impl(pipeline, impl):
        cmd = [
            str(opt),
            f"--pass-pipeline={candidate}",
            str(impl.mlir),
            "-o",
            str(impl.lifted_mlir),
        ]
        result = run(cmd)
        if result.returncode == 0:
            break
        last_cmd = cmd
        last_result = result
        if "tilelift-extract-block found no gpu_kernel.block noop" not in result.stderr:
            break
    else:
        result = last_result
        cmd = last_cmd or []
    if result.returncode != 0:
        return {
            "case": impl.case_name,
            "implementation": impl.name,
            "status": "lower_failed",
            "input": str(impl.mlir),
            "cmd": cmd,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    return {
        "case": impl.case_name,
        "implementation": impl.name,
        "status": "ok",
        "input": str(impl.mlir),
        "lifted_mlir": str(impl.lifted_mlir),
    }


def print_backend(opt: Path, impl: Impl, backend: str) -> dict:
    output = impl.backend_python(backend)
    if backend == "triton":
        pass_args = ["--tile-print-triton"]
        if impl.metadata.get("triton_autotune") is False:
            pass_args.append("--tile-print-triton-disable-autotune")
            if "triton_num_warps" in impl.metadata:
                pass_args.append(
                    f"--tile-print-triton-num-warps={impl.metadata['triton_num_warps']}"
                )
            if "triton_num_stages" in impl.metadata:
                pass_args.append(
                    f"--tile-print-triton-num-stages={impl.metadata['triton_num_stages']}"
                )
    elif backend == "tilelang":
        pass_args = ["--tile-print-tilelang"]
    else:
        raise ValueError(f"unsupported backend: {backend}")

    cmd = [str(opt), *pass_args, str(impl.lifted_mlir), "-o", str(output)]
    result = run(cmd)
    if result.returncode != 0:
        return {
            "case": impl.case_name,
            "implementation": impl.name,
            "backend": backend,
            "status": "print_failed",
            "input": str(impl.lifted_mlir),
            "output": str(output),
            "cmd": cmd,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    return {
        "case": impl.case_name,
        "implementation": impl.name,
        "backend": backend,
        "status": "ok",
        "input": str(impl.lifted_mlir),
        "python": str(output),
    }


def report_failure(report: dict) -> None:
    backend = f" [{report['backend']}]" if "backend" in report else ""
    print(
        f"\n[{report['status']}] {report['case']}/{report['implementation']}{backend}",
        file=sys.stderr,
    )
    stderr = report.get("stderr", "").strip()
    stdout = report.get("stdout", "").strip()
    if stderr:
        print(stderr, file=sys.stderr)
    if stdout:
        print(stdout, file=sys.stderr)


def summarize_reports(reports: list[dict]) -> dict:
    lower_reports = [report for report in reports if "backend" not in report]
    backend_reports = [report for report in reports if "backend" in report]
    failed = [report for report in reports if report["status"] != "ok"]
    return {
        "implementations": len(lower_reports),
        "lower": {
            "ok": sum(report["status"] == "ok" for report in lower_reports),
            "failed": sum(report["status"] != "ok" for report in lower_reports),
            "total": len(lower_reports),
        },
        "backend_print": {
            "ok": sum(report["status"] == "ok" for report in backend_reports),
            "failed": sum(report["status"] != "ok" for report in backend_reports),
            "attempted": len(backend_reports),
        },
        "pipeline_steps": {
            "ok": len(reports) - len(failed),
            "failed": len(failed),
            "total": len(reports),
        },
    }


def format_summary(summary: dict) -> str:
    lower = summary["lower"]
    backend = summary["backend_print"]
    steps = summary["pipeline_steps"]
    return (
        f"summary: implementations={summary['implementations']} "
        f"lower_ok={lower['ok']}/{lower['total']} "
        f"lower_failed={lower['failed']} "
        f"backend_print_ok={backend['ok']}/{backend['attempted']} "
        f"backend_print_failed={backend['failed']} "
        f"pipeline_steps_ok={steps['ok']}/{steps['total']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate lifted MLIR and backend Python artifacts in each bench case directory."
    )
    parser.add_argument("path", type=Path, nargs="?", default=Path("bench"))
    parser.add_argument("--impl", help="only generate one implementation name")
    parser.add_argument(
        "--backend",
        choices=(*BACKENDS, "all"),
        default="triton",
        help="backend Python artifact to generate",
    )
    parser.add_argument("--opt", type=Path, default=Path("build/tilelift-opt"))
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    opt = resolve_path(args.opt)
    path = resolve_path(args.path)
    backends = list(BACKENDS) if args.backend == "all" else [args.backend]
    status_out = sys.stderr if args.json else sys.stdout

    reports: list[dict] = []
    for impl in discover_impls(path, args.impl):
        lower_report = lower_to_tile_ir(opt, impl, args.pipeline)
        reports.append(lower_report)
        if lower_report["status"] != "ok":
            print(f"{lower_report['status']} {impl.case_name}/{impl.name}", file=status_out)
            if not args.keep_going:
                break
            continue

        for backend in backends:
            backend_report = print_backend(opt, impl, backend)
            reports.append(backend_report)
            status = backend_report["status"]
            print(f"{status} {impl.case_name}/{impl.name} [{backend}]", file=status_out)
            if status != "ok" and not args.keep_going:
                break
        if reports[-1]["status"] != "ok" and not args.keep_going:
            break

    failed = [report for report in reports if report["status"] != "ok"]
    summary = summarize_reports(reports)
    if args.json:
        print(json.dumps({"reports": reports, "summary": summary}, indent=2))
    print(format_summary(summary), file=status_out)
    for report in failed:
        report_failure(report)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
