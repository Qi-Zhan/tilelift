from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PTX_BINARY_SUFFIXES = {".o", ".so", ".cubin", ".fatbin"}

COUNT_FIELDS = [
    "total_instr",
    "global_memory",
    "shared_memory",
    "tensor_core",
    "ldmatrix",
    "async_copy",
    "scalar_vector_alu",
    "scalar_alu",
    "vector_packed_alu",
    "math_convert",
    "param_register_setup",
    "index_bit_predicate",
    "warp_collective",
    "synchronization",
    "async_barrier",
    "control",
    "vectorized_memory",
    "vectorized_global_memory",
    "predicated_instr",
    "other_instr",
]

META_COUNT_FIELDS = [
    "ptx_files",
]

FEATURE_FIELDS = [
    "uses_tensor_core",
    "uses_async_copy",
    "uses_ldmatrix",
    "uses_vectorized_global_memory",
]


@dataclass(frozen=True)
class ImplInfo:
    case_dir: Path
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CodeArtifact:
    path: Path | None
    status: str
    source: str
    detail: str = ""


@dataclass(frozen=True)
class Point:
    case: str
    implementation: str
    backend: str
    artifact: Path | None
    size: dict[str, Any]
    speedup: float


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def discover_cases(bench_dir: Path) -> dict[str, dict[str, ImplInfo]]:
    cases: dict[str, dict[str, ImplInfo]] = {}
    for case_json in sorted(bench_dir.rglob("case.json")):
        data = json.loads(case_json.read_text())
        case_name = str(data["case"]["name"])
        impls: dict[str, ImplInfo] = {}
        for impl in data.get("implementations", []):
            impls[str(impl["name"])] = ImplInfo(case_json.parent, impl)
        cases[case_name] = impls
    return cases


def is_valid_perf_result(item: dict[str, Any]) -> bool:
    speedup = item.get("speedup_vs_cuda", 0.0)
    return (
        item.get("status") == "ok"
        and item.get("correct") is True
        and isinstance(speedup, (int, float))
        and speedup > 0
    )


def load_points(report_path: Path) -> list[Point]:
    payload = json.loads(report_path.read_text())
    points: list[Point] = []
    for report in payload.get("reports", []):
        case = str(report["case"])
        for impl in report.get("implementations", []):
            backend = str(impl.get("backend", ""))
            if backend not in {"triton", "tilelang"}:
                continue
            artifact_text = impl.get("artifact")
            artifact = resolve_path(Path(artifact_text)) if artifact_text else None
            for item in impl.get("results", []):
                if not is_valid_perf_result(item):
                    continue
                points.append(
                    Point(
                        case=case,
                        implementation=str(impl["implementation"]),
                        backend=backend,
                        artifact=artifact,
                        size=dict(item.get("size", {})),
                        speedup=float(item["speedup_vs_cuda"]),
                    )
                )
    return points


def size_key(size: dict[str, Any]) -> str:
    return json.dumps(size, sort_keys=True, separators=(",", ":"))


def filesystem_token(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "unknown"


def find_cuda_baseline_artifact(info: ImplInfo) -> CodeArtifact:
    cuda_source = Path(str(info.metadata["cuda"]))
    cache = info.case_dir / ".cache"
    candidates = [cache / f"{cuda_source.stem}.cuda.o"]
    candidates.extend(sorted(cache.glob(f"*{cuda_source.stem}*.cuda.o")))
    candidates.extend(sorted(cache.glob("*.so")))
    for candidate in candidates:
        if candidate.exists():
            return CodeArtifact(candidate, "ok", "cuda_baseline")
    return CodeArtifact(None, "missing_artifact", "cuda_baseline")


def compile_cuda_baseline_ptx(
    info: ImplInfo,
    output_dir: Path,
    nvcc: str | None,
    cuda_arch: str,
    timeout: int,
) -> CodeArtifact:
    if nvcc is None:
        return CodeArtifact(None, "no_nvcc", "cuda_baseline", "nvcc not found")
    source = info.case_dir / str(info.metadata["cuda"])
    if not source.exists():
        return CodeArtifact(None, "missing_artifact", "cuda_baseline", str(source))
    output_dir.mkdir(parents=True, exist_ok=True)
    ptx = output_dir / f"{filesystem_token(source.stem)}.cuda.ptx"
    if ptx.exists():
        return CodeArtifact(ptx, "ok", "cuda_baseline")
    cmd = [
        nvcc,
        "-ptx",
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        f"-arch={cuda_arch}",
        f"-I{info.case_dir}",
        str(source),
        "-o",
        str(ptx),
    ]
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            cwd=str(repo_root()),
        )
    except subprocess.TimeoutExpired:
        return CodeArtifact(None, "compile_timeout", "cuda_baseline", f"timed out after {timeout}s")
    log = output_dir / "compile.log"
    log.write_text("$ " + " ".join(cmd) + "\n\n" + proc.stdout + proc.stderr)
    if proc.returncode != 0:
        return CodeArtifact(None, "compile_failed", "cuda_baseline", (proc.stderr or proc.stdout)[-1000:])
    return CodeArtifact(ptx, "ok", "cuda_baseline")


def build_ptx_index(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            files.append(root)
            continue
        for path in root.rglob("*"):
            if path.is_file() and (path.suffix == ".ptx" or path.suffix in PTX_BINARY_SUFFIXES):
                files.append(path)
    return sorted(set(files))


def token_match_score(path: Path, point: Point) -> int:
    text = str(path).lower()
    case_tokens = {
        point.case.lower(),
        point.case.lower().replace("-", "_"),
    }
    impl_tokens = {
        point.implementation.lower(),
        point.implementation.lower().replace("-", "_"),
    }
    has_case = any(token and token in text for token in case_tokens)
    has_impl = any(token and token in text for token in impl_tokens)
    has_backend = point.backend.lower() in text
    if not (has_case and has_impl and has_backend):
        return 0
    return int(has_case) + int(has_impl) + int(has_backend)


def find_backend_artifact(
    point: Point,
    impl_info: ImplInfo | None,
    ptx_index: list[Path],
) -> CodeArtifact:
    candidates: list[Path] = []
    if point.artifact is not None:
        base = point.artifact
        candidates.extend(
            [
                base.with_suffix(".ptx"),
                base.with_name(base.stem + ".ptx"),
                base.with_name(base.stem + f".{point.backend}.ptx"),
            ]
        )
        cache = base.parent / ".cache"
        if cache.exists():
            candidates.extend(cache.glob(f"*{point.implementation}*{point.backend}*.ptx"))
            candidates.extend(cache.glob(f"*{point.implementation}*{point.backend}*.o"))
            candidates.extend(cache.glob(f"*{point.implementation}*{point.backend}*.so"))
    if impl_info is not None:
        base = impl_info.case_dir / f"{point.implementation}.{point.backend}.py"
        candidates.extend(
            [
                base.with_suffix(".ptx"),
                base.with_name(base.stem + ".ptx"),
                base.with_name(base.stem + f".{point.backend}.ptx"),
            ]
        )
        cache = impl_info.case_dir / ".cache"
        if cache.exists():
            candidates.extend(cache.glob(f"*{point.implementation}*{point.backend}*.ptx"))
            candidates.extend(cache.glob(f"*{point.implementation}*{point.backend}*.o"))
            candidates.extend(cache.glob(f"*{point.implementation}*{point.backend}*.so"))

    for candidate in candidates:
        if candidate.exists():
            return CodeArtifact(candidate, "ok", "backend")

    scored = [
        (token_match_score(path, point), path)
        for path in ptx_index
        if point.backend.lower() in str(path).lower()
    ]
    scored = [(score, path) for score, path in scored if score >= 3]
    if scored:
        scored.sort(key=lambda item: (-item[0], len(str(item[1]))))
        return CodeArtifact(scored[0][1], "ok", "backend")
    if impl_info is not None:
        backend_python = impl_info.case_dir / f"{point.implementation}.{point.backend}.py"
        if backend_python.exists():
            return CodeArtifact(backend_python, "missing_ptx", "backend")
    return CodeArtifact(point.artifact, "missing_ptx", "backend")


def extract_ptx(artifact: CodeArtifact, cuobjdump: str | None) -> tuple[str | None, str, str]:
    if artifact.path is None:
        return None, artifact.status, artifact.detail
    if not artifact.path.exists():
        return None, "missing_artifact", str(artifact.path)
    if artifact.path.suffix == ".ptx":
        return artifact.path.read_text(errors="replace"), "ok", ""
    if artifact.path.suffix not in PTX_BINARY_SUFFIXES:
        return None, artifact.status, f"not a PTX/binary artifact: {artifact.path}"
    if cuobjdump is None:
        return None, "no_cuobjdump", "cuobjdump not found"
    proc = subprocess.run(
        [cuobjdump, "--dump-ptx", str(artifact.path)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        return None, "extract_failed", (proc.stderr or proc.stdout)[-1000:]
    if not proc.stdout.strip():
        return None, "empty_ptx", ""
    return proc.stdout, "ok", ""


def tilelang_include_flags() -> list[str]:
    try:
        import tilelang
    except Exception:
        return []
    root = Path(tilelang.__file__).resolve().parent
    return [
        f"-I{root / 'src'}",
        f"-I{root / '3rdparty/cutlass/include'}",
    ]


def compile_tilelang_device_kernel(
    source: Path,
    output: Path,
    nvcc: str | None,
    cuda_arch: str,
    timeout: int,
) -> tuple[bool, str]:
    if nvcc is None:
        return False, "nvcc not found"
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        nvcc,
        "-ptx",
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        f"-arch={cuda_arch}",
        *tilelang_include_flags(),
        str(source),
        "-o",
        str(output),
    ]
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            cwd=str(repo_root()),
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    (output.parent / f"{output.stem}.compile.log").write_text(
        "$ " + " ".join(cmd) + "\n\n" + proc.stdout + proc.stderr
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout)[-1000:]
    return True, ""


def combine_ptx_files(ptx_files: list[Path], output: Path) -> Path | None:
    existing = [path for path in ptx_files if path.exists()]
    if not existing:
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    for path in sorted(existing):
        chunks.append(f"// ---- {path} ----\n")
        chunks.append(path.read_text(errors="replace"))
        chunks.append("\n")
    output.write_text("".join(chunks))
    return output


def worker_compile_backend_ptx(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(repo_root() / "scripts"))
    import run_bench
    import torch

    run_bench.torch = torch
    case_dir = resolve_path(args.worker_case_dir)
    output_dir = resolve_path(args.worker_output_dir)
    cache_dir = output_dir / "jit-cache"
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    os.environ["TILELANG_CACHE_DIR"] = str(cache_dir / "tilelang")
    os.environ["TVM_CACHE_DIR"] = str(cache_dir / "tvm")

    cfg = run_bench.load_case(case_dir)
    impl = next(item for item in cfg.implementations if item.name == args.worker_impl)
    artifact = run_bench.find_backend_artifact(cfg, impl, args.worker_backend)
    if artifact is None:
        raise FileNotFoundError(f"missing backend artifact for {cfg.name}/{impl.name} [{args.worker_backend}]")

    size = json.loads(args.worker_size_json)
    state = run_bench.create_case_state(impl, size)
    fn, _ = run_bench.backend_plan(impl, artifact.runner, state, args.worker_backend)
    fn()
    torch.cuda.synchronize()

    ptx_dir = output_dir / "ptx"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    ptx_files: list[Path] = []
    copied = 0
    for path in sorted(cache_dir.rglob("*.ptx")):
        dest = ptx_dir / f"jit_{copied:04d}_{path.name}"
        shutil.copy2(path, dest)
        ptx_files.append(dest)
        copied += 1

    if args.worker_backend == "tilelang":
        for idx, source in enumerate(sorted(cache_dir.rglob("device_kernel.cu"))):
            dest = ptx_dir / f"tilelang_device_{idx:04d}.ptx"
            ok, detail = compile_tilelang_device_kernel(
                source,
                dest,
                args.nvcc,
                args.cuda_arch,
                args.compile_timeout,
            )
            if ok:
                ptx_files.append(dest)
            else:
                (ptx_dir / f"tilelang_device_{idx:04d}.error.txt").write_text(detail)

    combined = combine_ptx_files(ptx_files, output_dir / "combined.ptx")
    print(
        json.dumps(
            {
                "ptx_files": [str(path) for path in ptx_files],
                "combined_ptx": None if combined is None else str(combined),
            }
        )
    )


def compile_backend_ptx(
    point: Point,
    impl_info: ImplInfo | None,
    output_root: Path,
    timeout: int,
    cuda_arch: str,
    nvcc: str | None,
) -> CodeArtifact:
    if impl_info is None:
        return CodeArtifact(None, "missing_case_metadata", "backend")
    digest = hashlib.sha1(size_key(point.size).encode()).hexdigest()[:10]
    out_dir = (
        output_root
        / filesystem_token(point.case)
        / filesystem_token(point.implementation)
        / point.backend
        / digest
    )
    combined = out_dir / "combined.ptx"
    if combined.exists():
        return CodeArtifact(combined, "ok", "backend_jit")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-compile-backend-ptx",
        "--worker-case-dir",
        str(impl_info.case_dir),
        "--worker-impl",
        point.implementation,
        "--worker-backend",
        point.backend,
        "--worker-size-json",
        size_key(point.size),
        "--worker-output-dir",
        str(out_dir),
        "--cuda-arch",
        cuda_arch,
        "--compile-timeout",
        str(timeout),
    ]
    if nvcc is not None:
        cmd.extend(["--nvcc", nvcc])
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            cwd=str(repo_root()),
        )
    except subprocess.TimeoutExpired:
        return CodeArtifact(None, "compile_timeout", "backend_jit", f"timed out after {timeout}s")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "worker.log").write_text("$ " + " ".join(cmd) + "\n\n" + proc.stdout + proc.stderr)
    if proc.returncode != 0:
        return CodeArtifact(None, "compile_failed", "backend_jit", (proc.stderr or proc.stdout)[-1000:])
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return CodeArtifact(None, "compile_json_failed", "backend_jit", str(exc))
    combined_text = payload.get("combined_ptx")
    if not combined_text:
        return CodeArtifact(None, "missing_ptx", "backend_jit", "JIT completed but no PTX was found")
    return CodeArtifact(Path(combined_text), "ok", "backend_jit")


def strip_ptx_comments(line: str) -> str:
    return line.split("//", 1)[0].strip()


def parse_opcode(line: str) -> tuple[str | None, bool]:
    line = strip_ptx_comments(line)
    if not line or line.startswith((".", "{", "}")):
        return None, False
    if ";" not in line:
        return None, False
    if line.endswith(":"):
        return None, False
    predicated = False
    if line.startswith("@"):
        predicated = True
        parts = line.split(None, 1)
        if len(parts) != 2:
            return None, predicated
        line = parts[1].strip()
    match = re.match(r"([A-Za-z][A-Za-z0-9_.]*)\b", line)
    if not match:
        return None, predicated
    return match.group(1), predicated


def is_vectorized_opcode(opcode: str) -> bool:
    return any(token in opcode for token in (".v2", ".v4", ".b128"))


def classify_opcode(opcode: str) -> str:
    if opcode.startswith(("mma", "wgmma")) or ".mma" in opcode:
        return "tensor_core"
    if opcode.startswith("ldmatrix"):
        return "ldmatrix"
    if opcode.startswith("cp.async"):
        return "async_copy"
    if opcode.startswith(("ld.shared", "st.shared")):
        return "shared_memory"
    if opcode.startswith(("ld.global", "st.global", "atom.global", "red.global")):
        return "global_memory"
    if opcode.startswith(("mbarrier", "barrier.async")):
        return "async_barrier"
    if opcode.startswith(("bar.sync", "barrier")):
        return "synchronization"
    if opcode.startswith(("shfl.sync", "redux.sync")):
        return "warp_collective"
    if opcode.startswith(("bra", "call", "ret", "setp", "selp", "vote")):
        return "control"
    if opcode.startswith(("ld.param", "mov")):
        return "param_register_setup"
    if (
        opcode.startswith(
            (
                "shl",
                "shr",
                "and",
                "or",
                "xor",
                "not",
                "bfe",
                "bfi",
                "prmt",
                "rem",
                "set.",
            )
        )
        or ".pred" in opcode
    ):
        return "index_bit_predicate"
    if opcode.startswith(("cvt", "div", "sqrt", "rsqrt", "rcp", "ex2", "lg2", "sin", "cos")):
        return "math_convert"
    if opcode.startswith(
        (
            "fma",
            "add",
            "sub",
            "mul",
            "mad",
            "neg",
            "abs",
            "min",
            "max",
        )
    ):
        if "f16x2" in opcode or ".v2" in opcode or ".v4" in opcode:
            return "vector_packed_alu"
        return "scalar_alu"
    return "other_instr"


def count_ptx_features(ptx: str | None) -> dict[str, int | bool]:
    counts: Counter[str] = Counter()
    if ptx is None:
        result: dict[str, int | bool] = {field: 0 for field in COUNT_FIELDS + META_COUNT_FIELDS}
        result.update({field: False for field in FEATURE_FIELDS})
        return result
    counts["ptx_files"] = max(1, sum(1 for line in ptx.splitlines() if line.startswith("// ---- ")))

    for line in ptx.splitlines():
        opcode, predicated = parse_opcode(line)
        if opcode is None:
            continue
        counts["total_instr"] += 1
        if predicated:
            counts["predicated_instr"] += 1
        category = classify_opcode(opcode)
        counts[category] += 1
        if category == "async_barrier":
            counts["synchronization"] += 1
        if category in {"scalar_alu", "vector_packed_alu", "math_convert"}:
            counts["scalar_vector_alu"] += 1
        if is_vectorized_opcode(opcode):
            counts["vectorized_memory"] += 1
            if opcode.startswith(("ld.global", "st.global")):
                counts["vectorized_global_memory"] += 1

    result = {field: int(counts[field]) for field in COUNT_FIELDS + META_COUNT_FIELDS}
    result["uses_tensor_core"] = counts["tensor_core"] > 0
    result["uses_async_copy"] = counts["async_copy"] > 0
    result["uses_ldmatrix"] = counts["ldmatrix"] > 0
    result["uses_vectorized_global_memory"] = counts["vectorized_global_memory"] > 0
    return result


def make_row(
    point: Point,
    code_variant: str,
    artifact: CodeArtifact,
    ptx_status: str,
    ptx_detail: str,
    features: dict[str, int | bool],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case": point.case,
        "implementation": point.implementation,
        "backend": point.backend,
        "size_key": size_key(point.size),
        "code_variant": code_variant,
        "speedup_vs_cuda": point.speedup,
        "artifact_path": "" if artifact.path is None else str(artifact.path),
        "artifact_source": artifact.source,
        "ptx_status": ptx_status,
        "ptx_detail": ptx_detail,
    }
    row.update(features)
    return row


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, dict[str, Any]] = {}
    status_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        variant = str(row["code_variant"])
        status_counts[variant][str(row["ptx_status"])] += 1
        if row["ptx_status"] != "ok":
            continue
        summary = by_variant.setdefault(
            variant,
            {
                "num_rows_with_ptx": 0,
                **{field: 0 for field in COUNT_FIELDS},
                **{field: 0 for field in META_COUNT_FIELDS},
                **{field: 0 for field in FEATURE_FIELDS},
            },
        )
        summary["num_rows_with_ptx"] += 1
        for field in COUNT_FIELDS + META_COUNT_FIELDS:
            summary[field] += int(row[field])
        for field in FEATURE_FIELDS:
            summary[field] += int(bool(row[field]))

    deltas = {
        "num_pairs_with_ptx": 0,
        "backend_fewer_barriers": 0,
        "backend_reduced_shared_memory": 0,
        "backend_more_tensor_core": 0,
        "backend_more_vectorized_global_memory": 0,
    }
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            str(row["case"]),
            str(row["implementation"]),
            str(row["backend"]),
            str(row["size_key"]),
        )
        grouped[key][str(row["code_variant"])] = row
    for pair in grouped.values():
        original = pair.get("original_cuda")
        backend = pair.get("backend")
        if not original or not backend:
            continue
        if original["ptx_status"] != "ok" or backend["ptx_status"] != "ok":
            continue
        deltas["num_pairs_with_ptx"] += 1
        deltas["backend_fewer_barriers"] += int(
            int(backend["synchronization"]) < int(original["synchronization"])
        )
        deltas["backend_reduced_shared_memory"] += int(
            int(backend["shared_memory"]) < int(original["shared_memory"])
        )
        deltas["backend_more_tensor_core"] += int(
            int(backend["tensor_core"]) > int(original["tensor_core"])
        )
        deltas["backend_more_vectorized_global_memory"] += int(
            int(backend["vectorized_global_memory"]) > int(original["vectorized_global_memory"])
        )

    return {
        "status_counts": {key: dict(value) for key, value in status_counts.items()},
        "by_variant": by_variant,
        "deltas": deltas,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case",
        "implementation",
        "backend",
        "size_key",
        "code_variant",
        "speedup_vs_cuda",
        "artifact_path",
        "artifact_source",
        "ptx_status",
        "ptx_detail",
        *COUNT_FIELDS,
        *META_COUNT_FIELDS,
        *FEATURE_FIELDS,
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cached_extract_ptx(
    artifact: CodeArtifact,
    cuobjdump: str | None,
    cache: dict[Path, tuple[str | None, str, str]],
) -> tuple[str | None, str, str]:
    if artifact.path is None:
        return extract_ptx(artifact, cuobjdump)
    if artifact.path not in cache:
        cache[artifact.path] = extract_ptx(artifact, cuobjdump)
    return cache[artifact.path]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect coarse PTX instruction features for correctness-valid benchmark results."
    )
    parser.add_argument("--benchmark-json", type=Path, default=Path("bench/benchmark_results.json"))
    parser.add_argument("--bench-dir", type=Path, default=Path("bench"))
    parser.add_argument("--ptx-root", type=Path, action="append", default=[])
    parser.add_argument("--csv", type=Path, default=Path(".cache/gpu-code-features/features.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path(".cache/gpu-code-features/summary.json"))
    parser.add_argument("--cuobjdump", default=shutil.which("cuobjdump"))
    parser.add_argument("--nvcc", default=shutil.which("nvcc"))
    parser.add_argument("--cuda-arch", default="sm_80")
    parser.add_argument("--compile-timeout", type=int, default=300)
    parser.add_argument(
        "--ptx-output-dir",
        type=Path,
        default=Path(".cache/gpu-code-features/ptx"),
    )
    parser.add_argument(
        "--no-compile-missing-ptx",
        action="store_true",
        help="only scan existing PTX/binaries; do not compile missing PTX",
    )
    parser.add_argument("--worker-compile-backend-ptx", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-case-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-impl", help=argparse.SUPPRESS)
    parser.add_argument("--worker-backend", choices=("triton", "tilelang"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-size-json", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_compile_backend_ptx:
        worker_compile_backend_ptx(args)
        return

    benchmark_json = resolve_path(args.benchmark_json)
    bench_dir = resolve_path(args.bench_dir)
    ptx_output_dir = resolve_path(args.ptx_output_dir)
    compile_missing = not args.no_compile_missing_ptx
    ptx_roots = [resolve_path(path) for path in args.ptx_root]
    if not ptx_roots:
        ptx_roots = [bench_dir, repo_root() / ".cache"]

    cases = discover_cases(bench_dir)
    points = load_points(benchmark_json)
    ptx_index = build_ptx_index(ptx_roots)

    rows: list[dict[str, Any]] = []
    ptx_cache: dict[Path, tuple[str | None, str, str]] = {}

    for point in points:
        impl_info = cases.get(point.case, {}).get(point.implementation)
        if impl_info is None:
            missing = CodeArtifact(None, "missing_case_metadata", "case_json")
            features = count_ptx_features(None)
            rows.append(make_row(point, "original_cuda", missing, missing.status, "", features))
        else:
            original = find_cuda_baseline_artifact(impl_info)
            if compile_missing and original.status != "ok":
                original = compile_cuda_baseline_ptx(
                    impl_info,
                    ptx_output_dir / "original_cuda" / filesystem_token(point.case) / filesystem_token(point.implementation),
                    args.nvcc,
                    args.cuda_arch,
                    args.compile_timeout,
                )
            ptx, status, detail = cached_extract_ptx(original, args.cuobjdump, ptx_cache)
            rows.append(
                make_row(
                    point,
                    "original_cuda",
                    original,
                    status,
                    detail,
                    count_ptx_features(ptx),
                )
            )

        backend_artifact = find_backend_artifact(point, impl_info, ptx_index)
        if compile_missing and backend_artifact.status != "ok":
            backend_artifact = compile_backend_ptx(
                point,
                impl_info,
                ptx_output_dir / "backend",
                args.compile_timeout,
                args.cuda_arch,
                args.nvcc,
            )
        ptx, status, detail = cached_extract_ptx(backend_artifact, args.cuobjdump, ptx_cache)
        rows.append(
            make_row(
                point,
                "backend",
                backend_artifact,
                status,
                detail,
                count_ptx_features(ptx),
            )
        )

    summary = {
        "metadata": {
            "benchmark_json": str(benchmark_json),
            "bench_dir": str(bench_dir),
            "ptx_roots": [str(path) for path in ptx_roots],
            "cuobjdump": args.cuobjdump,
            "nvcc": args.nvcc,
            "cuda_arch": args.cuda_arch,
            "compile_missing_ptx": compile_missing,
            "ptx_output_dir": str(ptx_output_dir),
            "num_valid_points": len(points),
            "num_rows": len(rows),
        },
        **summarize_rows(rows),
    }

    write_csv(resolve_path(args.csv), rows)
    summary_path = resolve_path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {resolve_path(args.csv)}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(1)
