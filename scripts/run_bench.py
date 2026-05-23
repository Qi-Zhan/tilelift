from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import math
import operator
import subprocess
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
    dtype: str
    output_dtype: str
    sizes: list[dict[str, int | float]] | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CaseConfig:
    root: Path
    name: str
    category: str
    atol: float
    rtol: float
    sizes: list[dict[str, int | float]]
    warmup: int
    iters: int
    implementations: list[ImplConfig]


@dataclass(frozen=True)
class BackendArtifact:
    path: Path
    runner: Callable[..., Any]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def red(text: str) -> str:
    return f"{RED}{text}{RESET}"


def module_identifier(name: str) -> str:
    chars = [c if c.isalnum() or c == "_" else "_" for c in name]
    result = "".join(chars)
    if not result or result[0].isdigit():
        result = "_" + result
    return result


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def parse_sizes(raw_sizes: Any, owner: str) -> list[dict[str, int | float]]:
    if not isinstance(raw_sizes, list) or not raw_sizes:
        raise ValueError(f"{owner} must provide a non-empty sizes list")
    sizes = []
    for entry in raw_sizes:
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"{owner} has an invalid size entry: {entry!r}")
        parsed = {}
        for key, value in entry.items():
            if not isinstance(value, (int, float)):
                raise ValueError(f"{owner} size value {key} must be numeric, got {value!r}")
            parsed[key] = value
        sizes.append(parsed)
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


def cuda_signature(impl: ImplConfig) -> list[dict[str, Any]]:
    signature = impl.metadata.get("cuda_signature")
    if not isinstance(signature, list) or not signature:
        raise ValueError(f"{impl.name} must provide cuda_signature metadata")
    return signature


def torch_check(dtype: str) -> str:
    if dtype == "float32":
        return "torch::kFloat32"
    if dtype == "float64":
        return "torch::kFloat64"
    if dtype == "float16":
        return "torch::kHalf"
    if dtype == "bfloat16":
        return "torch::kBFloat16"
    if dtype == "int32":
        return "torch::kInt32"
    if dtype == "int64":
        return "torch::kInt64"
    if dtype == "int8":
        return "torch::kInt8"
    if dtype == "uint8":
        return "torch::kUInt8"
    if dtype == "uint64":
        return "torch::kUInt64"
    raise NotImplementedError(f"unsupported dtype: {dtype}")


def data_ptr_expr(name: str, dtype: str) -> str:
    if dtype == "float32":
        return f"{name}.data_ptr<float>()"
    if dtype == "float64":
        return f"{name}.data_ptr<double>()"
    if dtype == "float16":
        return f"reinterpret_cast<half *>({name}.data_ptr<at::Half>())"
    if dtype == "bfloat16":
        return f"reinterpret_cast<__nv_bfloat16 *>({name}.data_ptr<at::BFloat16>())"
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


def wrapper_includes(dtypes: set[str], c_types: set[str]) -> str:
    lines = ["#include <torch/extension.h>"]
    if "float16" in dtypes or any("half" in c_type for c_type in c_types):
        lines.insert(0, "#include <cuda_fp16.h>")
    if "bfloat16" in dtypes or any("bfloat16" in c_type for c_type in c_types):
        lines.insert(0, "#include <cuda_bf16.h>")
    if any(token in c_type for c_type in c_types for token in ("uint64_t", "int64_t", "uint32_t", "int32_t", "uint8_t", "int8_t")):
        lines.insert(0, "#include <stdint.h>")
    return "\n".join(lines)


def build_cuda_wrapper_source(impl: ImplConfig) -> str:
    signature = cuda_signature(impl)
    tensor_args = [arg for arg in signature if arg.get("kind") == "tensor"]
    c_types = {str(arg["c_type"]) for arg in signature}
    dtypes = {str(arg["dtype"]) for arg in tensor_args}

    extern_args = ", ".join(f"{arg['c_type']} {arg['name']}" for arg in signature)
    py_args = ", ".join(
        f"{'torch::Tensor' if arg.get('kind') == 'tensor' else arg['c_type']} {arg['name']}"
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
            checks.append(f'TORCH_CHECK({name}.is_cuda(), "{name} must be CUDA");')
            checks.append(f'TORCH_CHECK({name}.scalar_type() == {torch_check(dtype)}, "{name} dtype mismatch");')
            checks.append(f'TORCH_CHECK({name}.is_contiguous(), "{name} must be contiguous");')
            call_args.append(data_ptr_expr(name, dtype))
        elif kind == "numel":
            tensor = str(arg["tensor"])
            call_args.append(f"static_cast<{arg['c_type']}>({tensor}.numel())")
        elif kind == "scalar":
            call_args.append(name)
        else:
            raise NotImplementedError(f"unsupported cuda_signature kind: {kind}")

    return f"""
{wrapper_includes(dtypes, c_types)}

extern "C" void {impl.launch_symbol}({extern_args});

static void run({py_args}) {{
  {' '.join(checks)}
  {impl.launch_symbol}({', '.join(call_args)});
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
  m.def("run", &run);
}}
"""


def build_cuda_baseline(cfg: CaseConfig, impl: ImplConfig) -> Any:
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
    wrapper_source = build_cuda_wrapper_source(impl)
    wrapper.write_text(wrapper_source)
    digest = hashlib.sha1(
        (str(impl.cuda_source) + "\n" + impl.launch_symbol + "\n" + wrapper_source).encode()
    ).hexdigest()[:10]
    module_name = module_identifier(f"tilelift_bench_{cfg.name}_{impl.name}_{digest}")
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
    if name == "float64":
        return torch.float64
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "int32":
        return torch.int32
    if name == "int64":
        return torch.int64
    if name == "int8":
        return torch.int8
    if name == "uint8":
        return torch.uint8
    if name == "uint64":
        return torch.uint64
    raise NotImplementedError(f"unsupported dtype: {name}")


def max_abs_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    actual_f = actual.to(torch.float64)
    expected_f = expected.to(torch.float64)
    diff = (actual_f - expected_f).abs()
    same_nan = torch.isnan(actual_f) & torch.isnan(expected_f)
    same_posinf = torch.isposinf(actual_f) & torch.isposinf(expected_f)
    same_neginf = torch.isneginf(actual_f) & torch.isneginf(expected_f)
    same_nonfinite = same_nan | same_posinf | same_neginf
    any_nonfinite = ~torch.isfinite(actual_f) | ~torch.isfinite(expected_f)
    mismatched_nonfinite = any_nonfinite & ~same_nonfinite
    diff = torch.where(same_nonfinite, torch.zeros_like(diff), diff)
    diff = torch.where(mismatched_nonfinite, torch.full_like(diff, float("inf")), diff)
    max_abs = diff.max().item()
    denom = expected_f.abs().clamp_min(1e-12)
    max_rel = (diff / denom).max().item()
    return max_abs, max_rel


def aggregate_error(values: list[float]) -> float:
    if any(math.isnan(value) for value in values):
        return float("nan")
    return max(values)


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


EXPR_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def eval_size_expr(expr: Any, size: dict[str, int | float]) -> int:
    if isinstance(expr, int):
        return expr
    if isinstance(expr, float):
        return int(expr)

    def eval_node(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in size:
            return size[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in EXPR_OPS:
            return EXPR_OPS[type(node.op)](eval_node(node.left), eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in EXPR_OPS:
            return EXPR_OPS[type(node.op)](eval_node(node.operand))
        raise ValueError(f"unsupported size expression: {expr!r}")

    return int(eval_node(ast.parse(str(expr), mode="eval").body))


def tensor_numel(arg: dict[str, Any], size: dict[str, int | float]) -> int:
    shape = arg.get("shape")
    if shape is None:
        raise ValueError(f"tensor argument {arg['name']} must provide a shape")
    dims = shape if isinstance(shape, list) else [shape]
    numel = 1
    for dim in dims:
        numel *= eval_size_expr(dim, size)
    return int(numel)


def random_tensor(
    numel: int,
    dtype_name: str,
    low: int | None = None,
    high: int | None = None,
) -> torch.Tensor:
    dtype = torch_dtype(dtype_name)
    if dtype_name in ("float32", "float64", "float16", "bfloat16"):
        if low is not None or high is not None:
            min_value = 0.0 if low is None else float(low)
            max_value = 1.0 if high is None else float(high)
            return (
                torch.empty((numel,), dtype=dtype, device="cuda")
                .uniform_(min_value, max_value)
                .contiguous()
            )
        return torch.randn((numel,), dtype=dtype, device="cuda").contiguous()
    if dtype_name == "int32":
        return torch.randint(
            -(2**31) if low is None else low,
            2**31 - 1 if high is None else high + 1,
            (numel,),
            dtype=dtype,
            device="cuda",
        ).contiguous()
    if dtype_name == "int64":
        return torch.randint(
            -(2**31) if low is None else low,
            2**31 - 1 if high is None else high + 1,
            (numel,),
            dtype=dtype,
            device="cuda",
        ).contiguous()
    if dtype_name == "int8":
        return torch.randint(
            -128 if low is None else low,
            127 if high is None else high + 1,
            (numel,),
            dtype=dtype,
            device="cuda",
        ).contiguous()
    if dtype_name == "uint8":
        return torch.randint(
            0 if low is None else low,
            255 if high is None else high + 1,
            (numel,),
            dtype=dtype,
            device="cuda",
        ).contiguous()
    if dtype_name == "uint64":
        return torch.randint(
            0 if low is None else low,
            2**31 - 1 if high is None else high + 1,
            (numel,),
            dtype=dtype,
            device="cuda",
        ).contiguous()
    raise NotImplementedError(f"unsupported dtype: {dtype_name}")


def initialized_tensor(arg: dict[str, Any], size: dict[str, int | float]) -> torch.Tensor | None:
    init = arg.get("init")
    if init is None:
        return None
    if not isinstance(init, dict):
        raise ValueError(f"tensor argument {arg['name']} has invalid init metadata")

    init_type = init.get("type")
    dtype_name = str(arg["dtype"])
    numel = tensor_numel(arg, size)
    if init_type == "permutation_prefix":
        limit = eval_size_expr(init["limit"], size)
        if limit < numel:
            raise ValueError(f"permutation_prefix limit {limit} is smaller than tensor size {numel}")
        return torch.randperm(limit, dtype=torch_dtype(dtype_name), device="cuda")[:numel].contiguous()
    if init_type == "values":
        values = init.get("values")
        if not isinstance(values, list):
            raise ValueError(f"tensor argument {arg['name']} values initializer must be a list")
        if len(values) != numel:
            raise ValueError(f"tensor argument {arg['name']} values initializer has {len(values)} values, expected {numel}")
        return torch.tensor(values, dtype=torch_dtype(dtype_name), device="cuda").contiguous()
    if init_type == "monotonic_prefix":
        if numel < 1:
            raise ValueError(f"tensor argument {arg['name']} monotonic_prefix needs at least one element")
        multiple = eval_size_expr(init.get("multiple", 1), size)
        if multiple <= 0:
            raise ValueError(f"tensor argument {arg['name']} monotonic_prefix multiple must be positive")
        min_step = eval_size_expr(init.get("min_step", multiple), size)
        max_step = eval_size_expr(init.get("max_step", min_step), size)
        if min_step <= 0 or max_step < min_step:
            raise ValueError(f"tensor argument {arg['name']} monotonic_prefix has invalid step bounds")
        min_units = math.ceil(min_step / multiple)
        max_units = math.floor(max_step / multiple)
        if max_units < min_units:
            raise ValueError(f"tensor argument {arg['name']} monotonic_prefix has no valid step multiple")
        units = torch.randint(
            min_units,
            max_units + 1,
            (numel - 1,),
            dtype=torch_dtype(dtype_name),
            device="cuda",
        )
        increments = (units * multiple).to(torch_dtype(dtype_name))
        zero = torch.zeros((1,), dtype=torch_dtype(dtype_name), device="cuda")
        return torch.cat((zero, torch.cumsum(increments, dim=0))).to(
            torch_dtype(dtype_name)
        ).contiguous()

    raise NotImplementedError(f"unsupported tensor initializer: {init_type}")


def is_mutable_tensor_arg(arg: dict[str, Any]) -> bool:
    return arg.get("kind") == "tensor" and not str(arg.get("c_type", "")).lstrip().startswith("const ")


def create_case_state(impl: ImplConfig, size: dict[str, int | float]) -> dict[str, Any]:
    state: dict[str, Any] = dict(size)
    for arg in cuda_signature(impl):
        if arg.get("kind") != "tensor":
            continue
        name = str(arg["name"])
        low = arg.get("random_min")
        high = arg.get("random_max")
        value = initialized_tensor(arg, size)
        if value is None:
            value = random_tensor(
                tensor_numel(arg, size),
                str(arg["dtype"]),
                None if low is None else eval_size_expr(low, size),
                None if high is None else eval_size_expr(high, size),
            )
        if is_mutable_tensor_arg(arg):
            state[f"{name}_cuda"] = value.clone()
            state[f"{name}_backend"] = value.clone()
        else:
            state[name] = value
    return state


def tensor_arg_value(state: dict[str, Any], arg: dict[str, Any], target: str) -> torch.Tensor:
    name = str(arg["name"])
    if is_mutable_tensor_arg(arg):
        return state[f"{name}_{target}"]
    return state[name]


def mutable_results(state: dict[str, Any], impl: ImplConfig, target: str) -> list[tuple[str, torch.Tensor]]:
    results = []
    for arg in cuda_signature(impl):
        if is_mutable_tensor_arg(arg):
            name = str(arg["name"])
            results.append((name, state[f"{name}_{target}"]))
    if results:
        return results
    raise ValueError(f"{impl.name} cuda_signature has no mutable tensor result")


def resolve_backend_results(
    returned: Any,
    outputs: list[tuple[str, torch.Tensor]],
) -> list[tuple[str, torch.Tensor]]:
    if returned is None:
        return outputs
    if isinstance(returned, torch.Tensor):
        return [(outputs[0][0], returned), *outputs[1:]]
    if isinstance(returned, (list, tuple)):
        if len(returned) == 0:
            return outputs
        if len(returned) != len(outputs):
            raise ValueError(f"backend returned {len(returned)} tensors for {len(outputs)} mutable results")
        resolved = []
        for (name, _), value in zip(outputs, returned, strict=True):
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"backend result {name} is {type(value).__name__}, expected torch.Tensor")
            resolved.append((name, value))
        return resolved
    if isinstance(returned, dict):
        resolved = []
        for name, fallback in outputs:
            value = returned.get(name, fallback)
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"backend result {name} is {type(value).__name__}, expected torch.Tensor")
            resolved.append((name, value))
        return resolved
    return outputs


def signature_tensor_arg(impl: ImplConfig, name: str) -> dict[str, Any]:
    for arg in cuda_signature(impl):
        if arg.get("kind") == "tensor" and arg.get("name") == name:
            return arg
    raise KeyError(f"{impl.name} cuda_signature has no tensor argument {name!r}")


def call_args(
    state: dict[str, Any],
    impl: ImplConfig,
    target: str,
    include_numel: bool,
    backend: str | None = None,
) -> list[Any]:
    args = []
    for arg in cuda_signature(impl):
        kind = arg.get("kind")
        if kind == "tensor":
            tensor = tensor_arg_value(state, arg, target)
            if backend == "tilelang" and arg.get("dtype") == "uint8":
                tensor = tensor.view(torch.int8)
            args.append(tensor)
        elif kind == "numel":
            if include_numel:
                tensor = tensor_arg_value(state, signature_tensor_arg(impl, str(arg["tensor"])), target)
                args.append(tensor.numel())
        elif kind == "scalar":
            args.append(state[str(arg["name"])])
        else:
            raise NotImplementedError(f"unsupported cuda_signature kind: {kind}")
    return args


def baseline_plan(impl: ImplConfig, cuda_lib: Any, state: dict[str, Any]) -> tuple[Callable[[], Any], list[tuple[str, torch.Tensor]]]:
    return lambda: cuda_lib.run(*call_args(state, impl, "cuda", include_numel=False)), mutable_results(state, impl, "cuda")


def backend_plan(
    impl: ImplConfig,
    runner: Callable[..., Any],
    state: dict[str, Any],
    backend: str,
) -> tuple[Callable[[], Any], list[tuple[str, torch.Tensor]]]:
    return (
        lambda: runner(
            *call_args(state, impl, "backend", include_numel=True, backend=backend)
        ),
        mutable_results(state, impl, "backend"),
    )


def run_impl(
    cfg: CaseConfig,
    impl: ImplConfig,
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
            cuda_lib = build_cuda_baseline(cfg, impl)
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
            state = create_case_state(impl, size)
            cuda_fn, expected = baseline_plan(impl, cuda_lib, state)
            cuda_fn()
            torch.cuda.synchronize()

            backend_fn, out = backend_plan(impl, backend_artifact.runner, state, backend)
            maybe_out = backend_fn()
            torch.cuda.synchronize()
            actual_outputs = resolve_backend_results(maybe_out, out)
            output_results = []
            for (expected_name, expected_tensor), (actual_name, actual_tensor) in zip(expected, actual_outputs, strict=True):
                if expected_name != actual_name:
                    raise ValueError(f"backend result name mismatch: expected {expected_name}, got {actual_name}")
                output_max_abs, output_max_rel = max_abs_rel_err(actual_tensor, expected_tensor)
                output_correct = (
                    not math.isnan(output_max_abs)
                    and not math.isnan(output_max_rel)
                    and (output_max_abs <= cfg.atol or output_max_rel <= cfg.rtol)
                )
                output_results.append(
                    {
                        "name": expected_name,
                        "correct": output_correct,
                        "max_abs_err": output_max_abs,
                        "max_rel_err": output_max_rel,
                    }
                )
            max_abs = aggregate_error([item["max_abs_err"] for item in output_results])
            max_rel = aggregate_error([item["max_rel_err"] for item in output_results])
            correct = all(item["correct"] for item in output_results)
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
                    "outputs": output_results,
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


def run_case(
    cfg: CaseConfig,
    backends: list[str],
    only_impl: str | None,
    repeat: int,
    log_case: bool = True,
) -> dict[str, Any]:
    if log_case:
        log(f"[case] {cfg.name}")
    implementations = []
    for impl in cfg.implementations:
        if only_impl is not None and impl.name != only_impl:
            continue

        artifacts = {backend: find_backend_artifact(cfg, impl, backend) for backend in backends}
        cuda_lib = None
        if any(artifact is not None for artifact in artifacts.values()):
            log(f"[cuda] {cfg.name}/{impl.name}")
            try:
                cuda_lib = build_cuda_baseline(cfg, impl)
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
            implementations.append(run_impl(cfg, impl, backend, artifacts[backend], cuda_lib, repeat))

    return {"case": cfg.name, "category": cfg.category, "implementations": implementations}


def failed_subprocess_impl(
    cfg: CaseConfig,
    impl: ImplConfig,
    backend: str,
    status: str,
    error: str,
    stdout: str = "",
    stderr: str = "",
) -> dict[str, Any]:
    return {
        "implementation": impl.name,
        "backend": backend,
        "status": status,
        "artifact": str(artifact_path(cfg, impl, backend)),
        "error": error,
        "stdout": stdout,
        "stderr": stderr,
        "results": [],
    }


def run_backend_subprocess(cfg: CaseConfig, impl: ImplConfig, backend: str, repeat: int) -> dict[str, Any]:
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
        cwd=str(repo_root()),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.stderr:
        sys.stderr.write(completed.stderr)
        sys.stderr.flush()
    if completed.returncode != 0:
        return failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_failed",
            f"worker exited with status {completed.returncode}",
            completed.stdout,
            completed.stderr,
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_json_failed",
            str(exc),
            completed.stdout,
            completed.stderr,
        )

    reports = payload.get("reports", [])
    if len(reports) != 1:
        return failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_json_failed",
            f"expected one worker report, got {len(reports)}",
            completed.stdout,
            completed.stderr,
        )
    implementations = reports[0].get("implementations", [])
    if len(implementations) != 1:
        return failed_subprocess_impl(
            cfg,
            impl,
            backend,
            "subprocess_json_failed",
            f"expected one worker implementation, got {len(implementations)}",
            completed.stdout,
            completed.stderr,
        )
    return implementations[0]


def run_case_subprocesses(cfg: CaseConfig, backends: list[str], only_impl: str | None, repeat: int) -> dict[str, Any]:
    log(f"[case] {cfg.name}")
    implementations = []
    for impl in cfg.implementations:
        if only_impl is not None and impl.name != only_impl:
            continue
        for backend in backends:
            implementations.append(run_backend_subprocess(cfg, impl, backend, repeat))
    return {"case": cfg.name, "category": cfg.category, "implementations": implementations}


def run_reports(path: Path, backends: list[str], only_impl: str | None, repeat: int, worker: bool) -> list[dict[str, Any]]:
    reports = []
    if worker:
        global torch
        if torch is None:
            import torch as torch_module

            torch = torch_module
        torch.set_grad_enabled(False)
        for case_dir in discover_cases(path):
            reports.append(run_case(load_case(case_dir), backends, only_impl, repeat, log_case=False))
        return reports

    for case_dir in discover_cases(path):
        reports.append(run_case_subprocesses(load_case(case_dir), backends, only_impl, repeat))
    return reports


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


def impl_has_correct_perf_result(impl: dict[str, Any]) -> bool:
    return any(is_correct_perf_result(item) for item in impl.get("results", []))


def short_error(text: str, limit: int = 160) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def impl_issue_reason(impl: dict[str, Any]) -> str:
    status = impl.get("status", "")
    if status == "missing":
        return "missing artifact"
    if status == "cuda_build_failed":
        return "cuda_build_failed: " + short_error(impl.get("error", ""))
    results = impl.get("results", [])
    if status not in ("ok", "missing") and not results:
        return f"{status}: " + short_error(impl.get("error", ""))

    if not results:
        return "no results"

    parts = []
    for item in results:
        if is_correct_perf_result(item):
            continue
        size = _format_size(item.get("size", {}))
        prefix = f"{size}: " if size else ""
        if item.get("status") != "ok":
            parts.append(prefix + f"{item.get('status')}: " + short_error(item.get("error", "")))
        elif item.get("correct") is not True:
            parts.append(
                prefix
                + "wrong "
                + f"max_abs={item.get('max_abs_err'):.3e} "
                + f"max_rel={item.get('max_rel_err'):.3e}"
            )
    return "; ".join(parts) if parts else "no correct perf result"


def print_critical_issues(reports: list[dict[str, Any]]) -> None:
    cuda_build_failed = []
    both_backends_failed = []

    for report in reports:
        by_name: dict[str, list[dict[str, Any]]] = {}
        for impl in report["implementations"]:
            by_name.setdefault(impl["implementation"], []).append(impl)

        for impl_name, impls in by_name.items():
            if any(impl.get("status") == "cuda_build_failed" for impl in impls):
                cuda_build_failed.append((report["case"], impl_name, impls))
                continue

            backend_impls = {
                impl.get("backend"): impl
                for impl in impls
                if impl.get("backend") in BACKENDS
            }
            if not all(backend in backend_impls for backend in BACKENDS):
                continue
            if any(impl_has_correct_perf_result(impl) for impl in backend_impls.values()):
                continue
            both_backends_failed.append((report["case"], impl_name, backend_impls))

    print()
    print("critical issues:")
    if not cuda_build_failed and not both_backends_failed:
        print("  none")
        return

    if cuda_build_failed:
        print("  cuda_build_failed:")
        for case, impl_name, impls in cuda_build_failed:
            reasons = [
                f"{impl['backend']}: {impl_issue_reason(impl)}"
                for impl in impls
                if impl.get("status") == "cuda_build_failed"
            ]
            print(f"    {case}/{impl_name} - " + " | ".join(reasons))

    if both_backends_failed:
        print("  no correct backend:")
        for case, impl_name, backend_impls in both_backends_failed:
            reasons = [
                f"{backend}: {impl_issue_reason(backend_impls[backend])}"
                for backend in BACKENDS
            ]
            print(f"    {case}/{impl_name} - " + " | ".join(reasons))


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
            if impl["status"] != "ok" and not impl["results"]:
                print(f"  status: {impl['status']} error={impl.get('error', '')}")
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
                outputs = item.get("outputs", [])
                if len(outputs) > 1:
                    for output in outputs:
                        output_correct = "correct=True" if output["correct"] else red("correct=False")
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
    print_critical_issues(reports)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run correctness and timing for generated bench artifacts.")
    parser.add_argument("path", type=Path, nargs="?", default=Path("bench"))
    parser.add_argument("--impl", help="only run one implementation name")
    parser.add_argument("--backend", choices=(*BACKENDS, "all"), default="triton")
    parser.add_argument("--repeat", type=int, default=3, help="interleaved timing repeats; use 1 for a faster run")
    parser.add_argument("--json", action="store_true", help="write JSON report to stdout")
    parser.add_argument("--report", type=Path, help="also write JSON report to this path")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    path = resolve_path(args.path)
    backends = list(BACKENDS) if args.backend == "all" else [args.backend]

    stdout = sys.stdout
    redirect = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with redirect:
        reports = run_reports(path, backends, args.impl, args.repeat, args.worker)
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
