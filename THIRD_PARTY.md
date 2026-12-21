# TileLift licensing and benchmark sources

The [MIT license](LICENSE) covers original TileLift code, including the compiler
in `include/`, `lib/` and `tool/`, and the build and benchmark tools. It does
not replace third-party licenses. The benchmark inputs, ports and corresponding
generated files are distributed with the terms of their source cases. The
compiler can be built without the benchmarks.

## LeetCUDA

The `sgemm` and `hgemm` directories in both `bench/` and `bench-amd/` use
[LeetCUDA](https://github.com/xlite-dev/LeetCUDA/tree/4cf743bdb99d5dc06aecc66de61eb4720fe4e826/kernels)
by DefTruth and contributors. These adaptations, including the SGEMM fixture
in [tests/pipeline](tests/pipeline/sgemm_sliced_k_f32.mlir), are distributed
under [GPL version 3](LICENSES/GPL-3.0.txt).

In May 2026 TileLift contributors extracted individual CUDA kernels, added
launch wrappers, and prepared MLIR inputs and generated implementations.
The HIP versions were added in June 2026. The CUDA and MLIR sources sit
alongside the generated files. See [the generation instructions](README.md#regenerate-artifacts)
and [HIP changes](bench-amd/AMD_HIP_CHANGES.md).

## HeCBench

Other cases come from [HeCBench](https://github.com/zjin-lcf/HeCBench) by
Zheming Jin and contributors. Its [BSD 3-Clause license](LICENSES/HeCBench.txt)
applies alongside case-specific notices. TileLift contributors extracted
kernels, added launch wrappers, prepared MLIR inputs and generated backends
in May 2026, and ported benchmarks to HIP in June 2026.

The table applies to matching directories in both benchmark trees. Names map
to `src/<name>-cuda` in HeCBench, except for `qkv_add_bias` (`qkv`) and
`quant_vllm` (`quantVLLM`). Identical license texts are included once.

| Case | Additional licenses and notices |
|---|---|
| `adam`, `adamw` | [Colossal-AI and DeepSpeed](LICENSES/HeCBench/adam.txt), [Less Wright](LICENSES/HeCBench/adamw.txt) |
| `concat`, `pool` | [LightSeq](LICENSES/HeCBench/concat.txt), [PaddlePaddle](LICENSES/HeCBench/pool.txt) |
| `convolutionDeformable` | [Charles Shang](LICENSES/HeCBench/convolutionDeformable.txt), [Microsoft](LICENSES/Microsoft-MIT.txt) and the Caffe notice in the source |
| `dense-embedding`, `dropout`, `dwconv`, `glu`, `nonzero`, `tensorAccessor`, `unfold` | [PyTorch](LICENSES/HeCBench/PyTorch.txt) |
| `gemv`, `scatter`, `winograd` | [Siping Wang](LICENSES/HeCBench/gemv.txt), [Matthias Fey](LICENSES/HeCBench/scatter.txt), [ChenyangZhang-cs](LICENSES/HeCBench/winograd.txt) |
| `layernorm`, `permute`, `qkv_add_bias`, `softmax-online` | [llm.c](LICENSES/HeCBench/llm.c.txt) |
| `layernorm` and `rmsnorm` reduction helpers, `topk` | [Primus-Turbo](LICENSES/Primus-Turbo.txt), [aiter](LICENSES/aiter.txt) |
| `lut-gemm`, `moe`, `quant_vllm` | [LUT-GEMM](LICENSES/HeCBench/lut-gemm.txt), [MoE](LICENSES/HeCBench/moe.txt), [vLLM](LICENSES/HeCBench/quantVLLM.txt) |
| `hadamard` | [Fast Hadamard Transform](LICENSES/fast-hadamard-transform.txt) and [authors](LICENSES/fast-hadamard-transform-AUTHORS) |
| `softmax-fused` | [FlashAttention](LICENSES/HeCBench/softmax-fused.txt) and [authors](LICENSES/flash-attention-AUTHORS) |
| `tensorT` | [LGPL version 3](LICENSES/LGPL-3.0.txt) with the [incorporated GPL version 3](LICENSES/GPL-3.0.txt) |
| `addBiasQKV`, `addBiasResidualLayerNorm`, `attention-paged`, `crossEntropy`, `gelu`, `quantAQLM`, `relu`, `word2vec` | [Apache License 2.0](LICENSES/Apache-2.0.txt) and the notices in the sources |
| `layout`, `scan2` | AMD notices and redistribution terms in the sources |
| `convolutionSeparable`, `f16sp` | NVIDIA CUDA sample notices below |

This software contains source code provided by NVIDIA Corporation.
The original headers in [convolutionSeparable](bench/convolutionSeparable/conv.h)
and [f16sp](bench/f16sp/main.cu) refer to the NVIDIA agreement accompanying
the respective CUDA samples. Those files and their ports remain subject to
those terms. The notices in individual sources also apply when a case is
used separately.
