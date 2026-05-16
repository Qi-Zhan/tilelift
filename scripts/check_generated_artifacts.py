from __future__ import annotations

import argparse
import difflib
import json
import sys
import tempfile
from pathlib import Path

from generate_artifacts import (
    BACKENDS,
    DEFAULT_PIPELINE,
    Impl,
    discover_impls_with_output,
    lower_to_tile_ir,
    print_backend,
    resolve_path,
)


def read_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text().splitlines(keepends=True)


def diff_text(expected: Path, actual: Path, fromfile: str, tofile: str) -> str:
    return "".join(
        difflib.unified_diff(
            read_lines(expected),
            read_lines(actual),
            fromfile=fromfile,
            tofile=tofile,
        )
    )


def compare_artifact(
    impl: Impl, generated: Path, existing: Path, label: str, show_diff: bool
) -> dict | None:
    generated_exists = generated.exists()
    existing_exists = existing.exists()
    if generated_exists and existing_exists and generated.read_bytes() == existing.read_bytes():
        return None

    report = {
        "case": impl.case_name,
        "implementation": impl.name,
        "artifact": label,
        "status": "different",
        "existing": str(existing),
        "generated": str(generated),
    }
    if not existing_exists:
        report["status"] = "missing_existing"
    elif not generated_exists:
        report["status"] = "missing_generated"
    if show_diff and generated_exists and existing_exists:
        report["diff"] = diff_text(existing, generated, str(existing), str(generated))
    return report


def print_report(report: dict) -> None:
    print(
        f"{report['status']} {report['case']}/{report['implementation']} "
        f"[{report.get('artifact', 'generate')}]",
        file=sys.stderr,
    )
    if "stderr" in report and report["stderr"].strip():
        print(report["stderr"].strip(), file=sys.stderr)
    if "diff" in report and report["diff"]:
        print(report["diff"], file=sys.stderr, end="")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate artifacts into a temporary mirror and report differences "
            "from files checked into the bench directory."
        )
    )
    parser.add_argument("path", type=Path, nargs="?", default=Path("bench/hecbench-new"))
    parser.add_argument("--impl", help="only check one implementation name")
    parser.add_argument(
        "--backend",
        choices=(*BACKENDS, "all", "none"),
        default="triton",
        help="backend Python artifact to check after lifted MLIR",
    )
    parser.add_argument("--opt", type=Path, default=Path("build/tilelift-opt"))
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--diff", action="store_true", help="print unified diffs")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    opt = resolve_path(args.opt)
    path = resolve_path(args.path)
    backends = [] if args.backend == "none" else (
        list(BACKENDS) if args.backend == "all" else [args.backend]
    )

    reports: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="tilelift-artifacts-") as tmp:
        output_root = Path(tmp) / "generated"
        impls = discover_impls_with_output(path, args.impl, output_root)
        for impl in impls:
            lower_report = lower_to_tile_ir(opt, impl, args.pipeline)
            if lower_report["status"] != "ok":
                reports.append(lower_report)
                if not args.keep_going:
                    break
                continue

            existing_lift = impl.case_dir / f"{impl.name}.lift.mlir"
            diff_report = compare_artifact(
                impl, impl.lifted_mlir, existing_lift, "lift.mlir", args.diff
            )
            if diff_report:
                reports.append(diff_report)

            for backend in backends:
                backend_report = print_backend(opt, impl, backend)
                if backend_report["status"] != "ok":
                    reports.append(backend_report)
                    if not args.keep_going:
                        break
                    continue

                existing_backend = impl.case_dir / f"{impl.name}.{backend}.py"
                generated_backend = impl.backend_python(backend)
                diff_report = compare_artifact(
                    impl, generated_backend, existing_backend, f"{backend}.py", args.diff
                )
                if diff_report:
                    reports.append(diff_report)

            if reports and reports[-1].get("status") not in {
                "different",
                "missing_existing",
                "missing_generated",
            } and not args.keep_going:
                break

    if args.json:
        print(json.dumps({"reports": reports}, indent=2))
    else:
        for report in reports:
            print_report(report)
        print(f"summary: differences_or_failures={len(reports)}")

    if reports:
        sys.exit(1)


if __name__ == "__main__":
    main()
