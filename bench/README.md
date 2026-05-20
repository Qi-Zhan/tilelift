# Bench Migration Status

This directory is the clean rewrite target for HECBench cases. The table below
tracks every case currently recorded in `bench/hecbench-master`, including
inactive or diagnosed cases. We migrate active implementations first, but the
full inventory stays visible so missing cases are obvious.

Rows marked `LEETCUDA` are imported from the legacy LeetCUDA cases, not from upstream
HeCBench. They are kept here so the unified artifact generation and benchmark
runner can cover them with the same metadata format.

<!-- CASE_JSON_STATUS_NOTES_START -->
## Migrated Case Metadata Notes

The following `status` and `notes` fields were removed from `case.json` files so those files stay limited to runner metadata. This table preserves the migrated bookkeeping text.

| File | Case | Impl | Status | Notes |
| --- | --- | --- | --- | --- |
| `adam/case.json` | `hecbench_new_adam` | `adam_f32` |  | Benchmark size is set to `vector_size=100000`, `time_step=200` to reduce launch-overhead skew. The wrapper keeps vector_size and time_step as runtime scalar arguments; it only removes host allocation, CPU reference, repeat loop, validation, and timing. The runner currently compares p only; m/v are also mutated but not independently compared yet. |
| `adamw/case.json` | `hecbench_new_adamw` | `fused_4bit` | blocked |  |
| `attention/case.json` | `hecbench_new_attention` | `kernel1_f32` |  | The runner currently compares the first mutable tensor, dot_product. The atomic exp_sum output is generated but not independently compared by run_bench yet. |
| `attention/case.json` | `hecbench_new_attention` | `fused_block_reduce` | not_activated |  |
| `attention/case.json` | `hecbench_new_attention` | `fused_warp_reduce` | not_activated |  |
| `attention/case.json` | `hecbench_new_attention` | `fused_mixed_reduce` | not_activated |  |
| `attention-paged/case.json` | `hecbench_new_attention_paged` | `paged_v1_f32_h32` |  | Copied for migration tracking. The original unsupported diagnosis is local-array projection in the paged attention logits/dot-product scratch path. |
| `attentionMergeState/case.json` | `hecbench_new_attention_merge_state` | `merge_f16` |  | Manual fixed MLIR preserves the upstream pack/thread mapping and scalarizes the 128-bit pack body. |
| `attentionMergeState/case.json` | `hecbench_new_attention_merge_state` | `merge_bf16` |  | Manual fixed MLIR preserves the upstream pack/thread mapping and scalarizes the 128-bit pack body. |
| `convolution1D/case.json` | `hecbench_new_convolution1d` | `conv1d_tiled` | not_activated |  |
| `convolution1D/case.json` | `hecbench_new_convolution1d` | `conv1d_tiled_caching` | not_activated |  |
| `convolution3D/case.json` | `hecbench_new_convolution3d` | `conv3d_s2` | migrated, correct | s2 grid-layout variant active; kernel math matches s1 and only permutes blockIdx mapping to `(M, Z, N)`. |
| `convolution3D/case.json` | `hecbench_new_convolution3d` | `conv3d_s3` | migrated, correct | s3 grid-layout variant active; kernel math matches s1 and only permutes blockIdx mapping to `(Z, N, M)`. |
| `convolution3D/case.json` | `hecbench_new_convolution3d` | `conv3d_s4` | not_activated |  |
| `convolutionDeformable/case.json` | `hecbench_new_convolutionDeformable` | `im2col_f32` |  | Copied for migration tracking. The preserved deformable sampling path still needs frontend MLIR and later affine.for iter_args lowering. |
| `convolutionSeparable/case.json` | `hecbench_new_convolution_separable` | `conv-rows` | tilelang_correct | TileLang now prints the surviving shared local `tt.make_ptr` as `T.alloc_shared`; formal upstream-size retest is correct but slower. Triton still fails on surviving local `tt.make_ptr`. |
| `convolutionSeparable/case.json` | `hecbench_new_convolution_separable` | `conv-cols` | tilelang_correct | TileLang now prints the surviving shared local `tt.make_ptr` as `T.alloc_shared`; formal upstream-size retest is correct but slower. Triton still fails on surviving local `tt.make_ptr`. |
| `crossEntropy/case.json` | `hecbench_new_cross_entropy` | `loss_bwd_f16` |  | Manual fixed MLIR preserves the upstream half specialization's explicit half arithmetic before f32 exp accumulation. |
| `dense-embedding/case.json` | `hecbench_new_dense_embedding` | `dense_esuhm` | blocked_lower_thread_dependent_loop_bound | Matches the original strided embedding loop and fails in lower-to-tile-ir with 'tilelift lower requires scalar loop bounds'. |
| `dense-embedding/case.json` | `hecbench_new_dense_embedding` | `dense_esuhm2` | blocked_lower_thread_dependent_loop_bound | Artifact generation currently fails in lower-to-tile-ir with 'tilelift lower requires scalar loop bounds' on the thread-dependent embedding loop. |
| `dense-embedding/case.json` | `hecbench_new_dense_embedding` | `dense_esuhm3` | migrated, correct | Flat embedding variant now has active MLIR and generated Triton/TileLang artifacts; runner uses monotonic prefix-offset tensor initialization. |
| `dropout/case.json` | `hecbench_new_dropout` | `fused_vec1` |  | Copied for migration tracking. The runner will compare b only if this eventually becomes runnable; mask is not independently compared yet. |
| `dropout/case.json` | `hecbench_new_dropout` | `fused_vec2` |  | Vectorized VEC2 dropout path. The wrapper uses !state instead of state ^= 1 to avoid a Polygeist bool xor type mismatch while preserving the upstream toggle semantics. The runner compares b only; mask is not independently compared yet. |
| `dropout/case.json` | `hecbench_new_dropout` | `fused_vec4` |  | Vectorized VEC4 dropout path. The wrapper uses !state instead of state ^= 1 to keep it aligned with VEC2, though the VEC4 branch does not use the toggle path. The runner compares b only; mask is not independently compared yet. |
| `dwconv/case.json` | `hecbench_new_dwconv` | `k3_packed` | not_activated |  |
| `dwconv1d/case.json` | `hecbench_new_dwconv1d` | `forward_f32` |  | Copied for migration tracking. The original unsupported diagnosis is LLVM byte GEPs from float4 reinterpret load/store paths. |
| `f16atomic/case.json` | `hecbench_new_f16atomic` | `f16_atomic_f16` | skipped: frontend unsupported | half2 atomicAdd path does not produce usable frontend MLIR. |
| `f16max/case.json` | `hecbench_new_f16max` | `hmax_half2` | blocked |  |
| `f16sp/case.json` | `hecbench_new_f16sp` | `native_fp32` | blocked |  |
| `f8cast/case.json` | `hecbench_new_f8cast` | `intrinsic_e4m3` | not_activated |  |
| `f8cast/case.json` | `hecbench_new_f8cast` | `ref_e5m2` | migrated, correct | Reference E5M2 conversion active; MLIR mirrors the upstream scalar bit-conversion control flow. |
| `f8cast/case.json` | `hecbench_new_f8cast` | `intrinsic_e5m2` | not_activated |  |
| `geglu/case.json` | `hecbench_new_geglu` | `geglu_vec` | migrated, partial | Faithful upstream 160-thread vector layout active at `dim_last=5120`; TileLang correct, Triton fails because generated `tl.arange(0, 160)` is not power-of-two. |
| `gemv/case.json` | `hecbench_new_gemv` | `gemv_int8_quantized` | blocked |  |
| `groupnorm/case.json` | `hecbench_new_groupnorm` | `forward_f32_accum_repaired` | blocked_lower_local_struct_memref2pointer | Uses the repaired frontend MLIR from hecbench-master, because the direct cgeist MLIR loses scalar accumulation semantics. Artifact generation now gets past the LLVM pointer null checks for optional mean/rstd outputs and fails on a thread-local struct alloca lowered through polygeist.memref2pointer plus LLVM field GEP/stores. The runner also currently compares the first mutable tensor only, so mean/rstd would need independent comparison support if this becomes runnable. |
| `layernorm/case.json` | `hecbench_new_layernorm` | `forward0_f32` | tilelang_correct | Copied for migration tracking. The missing reduce.cuh/utils.cuh helpers were restored from the sibling rmsnorm source. The wrapper avoids common.h host-only benchmark helpers and lowers __stcs(float*) to an ordinary float store for frontend MLIR generation. TileLang artifact generation and benchmark correctness pass; Triton remains blocked on local `tt.make_ptr`. |
| `layernorm/case.json` | `hecbench_new_layernorm` | `forward1_f32` | not_activated |  |
| `layernorm/case.json` | `hecbench_new_layernorm` | `forward2_f32` | not_activated |  |
| `lut-gemm/case.json` | `hecbench_new_lut_gemm` | `nqmv64_fp16` | skipped: frontend unsupported | half2 atomic accumulation path does not produce usable frontend MLIR. |
| `moe/case.json` | `hecbench_new_moe` | `softmax_tpb256` | skipped: frontend unsupported | CUB BlockReduce path crashes frontend lowering. |
| `moe/case.json` | `hecbench_new_moe` | `topk_tpb256` | skipped: pipeline unsupported | softmax + topk two-kernel path; softmax stage is frontend unsupported. |
| `moe-align/case.json` | `hecbench_new_moe_align` | `count_sort` |  | Copied for migration tracking. MLIR generated with -raise-scf-to-affine. If this becomes runnable, the current runner will compare sorted_token_ids only; cumsum_buffer is not independently compared. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_topk3` | migrated, correct | Scalar TOPK=3 path active with implementation-local `topk=3` metadata; MLIR keeps the upstream reduction loop shape. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_topk4` | migrated, correct | Scalar TOPK=4 path active with implementation-local `topk=4` metadata; MLIR keeps the upstream reduction loop shape. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_vec4_topk2` | not_activated |  |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_vec4_topk3` | not_activated |  |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_vec4_topk4` | not_activated |  |
| `nonzero/case.json` | `hecbench_new_nonzero` | `write_indices_i64` | not_activated |  |
| `quant3MatMul/case.json` | `hecbench_new_quant3MatMul` | `vecquant3_f32` |  | Copied for migration tracking. MLIR generated with -raise-scf-to-affine. The remaining blocker is affine.for iter_args in the 3-bit unpack/dequantize accumulation loop. |
| `quantAQLM/case.json` | `hecbench_new_quantAQLM` | `code1x16_matvec` | skipped: frontend unsupported | int4 + half2 warp path crashes cgeist before usable frontend MLIR. |
| `quantBnB/case.json` | `hecbench_new_quantBnB` | `kquantize` |  | Copied for migration tracking. The original unsupported diagnosis is Polygeist subindex over BlockLoad/BlockStore helper-object structs. |
| `quant_vllm/case.json` | `hecbench_new_quant_vllm` | `static_scaled_azp` | migrated, correct | Static-scale AZP path active with upstream `azp=54`; MLIR preserves round-to-int32, add-AZP, then int8 clamp semantics. |
| `quant_vllm/case.json` | `hecbench_new_quant_vllm` | `dynamic_scaled` | not_activated |  |
| `quant_vllm/case.json` | `hecbench_new_quant_vllm` | `dynamic_scaled_azp` | not_activated |  |
| `relu/case.json` | `hecbench_new_relu` | `relu_grad_impl1` |  | Manual fixed MLIR expresses the ReluGrad element semantics while preserving the upstream two-elements-per-thread launch mapping. |
| `relu/case.json` | `hecbench_new_relu` | `relu_grad_impl2` |  | Manual fixed MLIR expresses the ReluGrad element semantics while preserving the upstream eight-elements-per-thread launch mapping. |
| `resnet-kernels/case.json` | `hecbench_new_resnet_kernels` | `kernel_512_one_128` |  | Copied for migration tracking. The original unsupported diagnosis is SSA dominance failure from dynamic shared-memory tiled staging. |
| `rotary/case.json` | `hecbench_new_rotary` | `rotary_f32` | not_activated |  |
| `scan2/case.json` | `hecbench_new_scan2` | `scan_large_arrays_pipeline` | blocked |  |
| `scatterAdd/case.json` | `hecbench_new_scatterAdd` | `scatter_add2_f32` |  | Copied for migration tracking. The original unsupported diagnosis is dynamic shared-memory aliasing between float and int buffers. |
| `softmax/case.json` | `hecbench_new_softmax` | `optimized_softmax2` | not_activated |  |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `online2_f32` | blocked_lower_thread_dependent_scf_for | Artifact generation currently fails in lower-to-tile-ir on scf.for with a thread-dependent lower bound: for (i = laneId; i < C; i += warpSize). This should be handled by a general AffineBoundAnalysis-backed scf.for normalization, not by specializing C or adding a softmax-specific rule. |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `online1_f32` | not_activated |  |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `online3_f32` | not_activated |  |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `baseline_f32` | not_activated |  |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_256x1` |  | Upstream dispatch reaches store_kv_cache_256x1 when item_size=4. The runner currently compares the first mutable tensor, k_cache; v_cache is generated but not independently compared yet. |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_256x1_v4` | migrated, correct | Upstream aligned v4 dispatch active at `kv_*_stride=128`; generated IR expresses the `ulong4` copy as four scalar `uint64` stores per lane. |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_256x1_v2` | migrated, correct | Upstream aligned v2 dispatch active at `kv_*_stride=64`; generated IR expresses the `ulong2` copy as two scalar `uint64` stores per lane. |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_128x2` | migrated, correct | Upstream 128x2 dispatch shape active with `num_items=2`; each warp copies K on lanes 0-15 and V on lanes 16-31. |
| `topk/case.json` | `hecbench_new_topk` | `topk_radix_f32` |  | Copied for migration tracking. If this becomes runnable, the current runner will compare topk_ids only; topk_out is not independently compared. |
| `topk/case.json` | `hecbench_new_topk` | `topk_radix_sweep` | not_activated |  |
| `unfold/case.json` | `hecbench_new_unfold` | `backward_i32` | migrated, correct | Manual fixed MLIR preserves the upstream 64-thread, 4-elements-per-thread launch mapping. Metadata fixes `idx_dim = 0`, matching upstream `main.cu`. |
| `upsample/case.json` | `hecbench_new_upsample` | `forward2` | migrated, correct | Manual fixed MLIR preserves the upstream vectorized 2D launch with a fixed 16x16 block and scalarizes the float2 stores into four scalar stores. |
| `upsample/case.json` | `hecbench_new_upsample` | `backward2` | migrated, correct | Manual fixed MLIR preserves the upstream vectorized 2D launch with a fixed 16x16 block and scalarizes the float2 loads into four scalar loads. |
| `vadd/case.json` | `hecbench_new_vadd` | `base_direct_half_frontend` |  | Manual fixed MLIR because cgeist lowers the direct half operator path through an uninitialized local scratch value. |
| `vadd/case.json` | `hecbench_new_vadd` | `vectorized_elementwise_add` |  | Manual fixed MLIR preserves the upstream 8-elements-per-thread launch mapping while expressing the body as scalar half loads/adds/stores. |
| `vadd/case.json` | `hecbench_new_vadd` | `tv_elementwise_add` | migrated, correct | Manual fixed MLIR preserves the upstream TV-layout 16x256 block tile and 32x4 thread mapping while expressing the half2 body as scalar half loads/adds/stores. |
| `winograd/case.json` | `hecbench_new_winograd` | `conv2d_f32` |  | Copied for migration tracking. The original unsupported diagnosis is local scalar-array coercion in the Winograd tile transforms. |
| `word2vec/case.json` | `hecbench_new_word2vec` | `device_cbow` | blocked |  |

<!-- CASE_JSON_STATUS_NOTES_END -->

## Benchmark Checks

Historical benchmark measurements are stored in [`benchmark_results.json`](benchmark_results.json).
The file follows the same top-level `reports` / `summary` shape emitted by:

```bash
uv run python scripts/run_bench.py bench --backend all --repeat 3 --json
```

Regenerate artifacts before collecting fresh numbers with:

```bash
uv run python scripts/generate_artifacts.py bench --backend all --keep-going --json
```

## Migrated Implementations

| New case | Source | ABI | Status | Notes |
| --- | --- | --- | --- | --- |
| `silu_forward` | `hecbench-master/silu: silu_forward_kernel`, `silu_forward_kernel2` | `unary_elementwise_float32_n` | migrated, correct | scalar and vectorized forward variants |
| `silu_backward` | `hecbench-master/silu: silu_backward_kernel`, `silu_backward_kernel2`, `silu_backward_kernel3` | `binary_elementwise_f32_n` | migrated, correct | scalar, alternate scalar, and vectorized backward variants |
| `attention` | `hecbench-master/attention: attention_kernel1`, `attention_kernel2`, `attention_kernel3` | `attention_kernel_f32` | migrated, correct | standalone naive kernels active; fused reduce variants copied for tracking; runner compares `kernel1` dot_product but not atomic `exp_sum` independently |
| `adam` | `hecbench-master/adam: adam` | `adam_f32` | migrated, correct | benchmarked at `vector_size=100000`, `time_step=200` to reduce launch-overhead skew; upstream `main.cu/reference.h` copied; runner compares `p` only, `m/v` independent comparison pending |
| `adamw` | `hecbench-master/adamw: fused_4bit_kernel` | `fused_4bit` | skipped: frontend crash | CUDA wrapper, kernel header, and upstream `main.cu/reference.h` copied for tracking; CUB BlockReduce on packed 4-bit state crashes PolygeistMem2Reg with `replacement->val.getType() == elType` |
| `attention-paged` | `hecbench-master/attention-paged: paged_attention_v1_kernel` | `paged_v1_f32_h32` | blocked in lower | CUDA wrapper, headers, upstream `main.cu/reference.h`, and frontend MLIR copied/generated for tracking; later needs paged-attention local-array projection support |
| `attentionMergeState` | `hecbench-master/attentionMergeState: merge_attn_states_kernel` | `attention_merge_f32`; `attention_merge_f16`; `attention_merge_bf16` | migrated, correct | FP32 repaired path plus scalarized half/bfloat16 paths active; runner currently compares `output` only |
| `attentionMultiHead` | `hecbench-master/attentionMultiHead: mha` | `mha_f32` | skipped: frontend unsupported | CUDA wrapper and upstream `main.cu/reference.h` copied for tracking; cgeist crashes in PolygeistMem2Reg on CUB BlockReduce temporary forwarding before usable frontend MLIR is emitted |
| `convolution1D` | `hecbench-master/convolution1D: conv1d` | `conv1d_f32` | migrated, correct | basic FP32 path active at upstream largest size; tiled variants copied for tracking but not activated |
| `convolution3D` | `hecbench-master/convolution3D: conv3d_s1`, `conv3d_s2`, `conv3d_s3` | `conv3d_s1`, `conv3d_s2`, `conv3d_s3` | migrated, correct | basic FP32 s1/s2/s3 grid layouts active; s4 variant copied for tracking but not activated |
| `convolutionDeformable` | `hecbench-master/convolutionDeformable: modulated_deformable_im2col_gpu_kernel` | `im2col_f32` | blocked before lower | CUDA wrapper and helper sources copied for tracking, but frontend MLIR is missing; later needs affine.for iter_args lowering for bilinear sampling |
| `convolutionSeparable` | `hecbench-master/convolutionSeparable: conv_rows`, `conv_cols` | `conv_separable_f32` | migrated for TileLang, correct | upstream driver/reference sources copied; lower succeeds at upstream `8192x8192`; TileLang shared local memory printing is correct, Triton remains blocked on local `tt.make_ptr` |
| `dropout` | `hecbench-master/dropout: fused_dropout_kernel<VEC=1/2/4>` | `fused_vec1`; `fused_vec2`; `fused_vec4` | blocked before lower | CUDA wrappers copied/added for tracking; all three MLIR files generated with `-raise-scf-to-affine`; VEC2/VEC4 use an equivalent bool toggle spelling to avoid a Polygeist `arith.xori` type mismatch; later needs curand/std::pair state lowering |
| `dwconv` | `hecbench-master/dwconv: k3_rawptr` | `dwconv_k3_rawptr_f32` | migrated, correct | raw-pointer repaired k=3,m=1 path active; packed accessor variant copied for tracking but not activated |
| `dwconv1d` | `hecbench-master/dwconv1d: kernel_forward` | `forward_f32` | blocked before lower | CUDA wrapper copied for tracking, but frontend MLIR is missing; later needs float4 byte-GEP load/store handling |
| `qkv_add_bias` | `hecbench-master/qkv: add_bias` | `qkv_add_bias_f32` | migrated, correct | only the standalone bias-add kernel from the cuBLAS path |
| `permute` | `hecbench-master/permute: permute_kernel` | `permute_qkv_f32` | migrated, correct | QKV permute kernel at the upstream fixed shape; upstream `main.cu` copied |
| `pool` | `hecbench-master/pool: KernelPool2DGrad` | `avgpool2d_grad_f32` | migrated, correct | upstream-size AvgPool2D grad path; local accumulator is promoted to loop-carried SSA |
| `quant3MatMul` | `hecbench-master/quant3MatMul: VecQuant3MatMulKernel` | `vecquant3_f32` | blocked before lower | CUDA wrapper, helper header, and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine`; later needs 3-bit unpack/dequantize accumulation lowering |
| `quantAQLM` | `hecbench-master/quantAQLM: Code1x16MatVec` | `code1x16_matvec` | skipped: frontend unsupported | CUDA wrapper and upstream `main.cu` copied for tracking; int4 codebook + half2 warp path crashes cgeist before usable frontend MLIR |
| `quantBnB` | `hecbench-master/quantBnB: kQuantize` | `kquantize` | blocked before lower | CUDA wrapper, helper headers, and upstream `main.cu` copied for tracking, but frontend MLIR is missing; later needs BlockLoad/BlockStore helper-object lowering |
| `tensorAccessor` | `hecbench-master/tensorAccessor: raw_accessor_kernel` | `tensor_accessor_raw_f32` | migrated, correct | raw pointer accessor active; packed accessor source and upstream `main.cu` copied for tracking |
| `glu` | `hecbench-master/glu: glu_kernel` | `glu_f32` | migrated, correct | one parameterized kernel; upstream `main.cu/reference.h` copied for split-dimension sweep tracking |
| `layout` | `hecbench-master/layout: AoSKernel, SoAKernel` | `layout_i32` | migrated, correct | AoS and SoA integer layout reductions at the upstream fixed shape; upstream `main.cu` copied for tracking |
| `layernorm` | `hecbench-master/layernorm: layernorm_forward_kernel0, layernorm_forward_kernel1, layernorm_forward_kernel2` | `forward0_f32`; `forward1_f32`; `forward2_f32` | blocked before lower | upstream `main.cu/reference.h` copied for tracking; `forward0_f32` helper headers restored from sibling rmsnorm source and MLIR generated with `-raise-scf-to-affine`; forward1/forward2 remain tracking-only |
| `maxpool3d` | `hecbench-master/maxpool3d: maxpool3d` | `maxpool3d_f32` | migrated, correct | 2x2 max-pool at upstream full-size benchmark; upstream `main.cu` copied for tracking |
| `moe` | `hecbench-master/moe: moeSoftmax` | `softmax_tpb256` | skipped: frontend unsupported | CUDA wrapper and kernel header copied for tracking; TopK stage copied too; CUB BlockReduce softmax crashes frontend mem2reg |
| `moe-align` | `hecbench-master/moe-align: count_and_sort_expert_tokens_kernel` | `count_sort` | blocked before lower | CUDA wrapper and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine`; later needs thread-stride loop bound and atomic handling |
| `moe-sum` | `hecbench-master/moe-sum: moe_sum_kernel<TOPK=2/3/4>` | `moe_sum_topk2_f32`, `moe_sum_topk3_f32`, `moe_sum_topk4_f32` | migrated, correct | scalar TOPK=2/3/4 active on both backends; vec4 variants copied for tracking but not activated |
| `nonzero` | `hecbench-master/nonzero: write_indices` | `nonzero_i64_scalar_dims` | migrated, correct | scalar-dims repaired post-processing kernel active; original TensorDims by-value path copied for tracking but not activated |
| `concat` | `hecbench-master/concat: concat` | `concat_f32` | migrated, correct | one parameterized kernel; upstream `main.cu/reference.h` copied for `nhead`/split-size sweep tracking |
| `crossEntropy` | `hecbench-master/crossEntropy: loss_bwd` | `cross_entropy_loss_bwd_f32`; `cross_entropy_loss_bwd_f16` | migrated, correct | FP32 and half backward kernels active at upstream fixed shape; benchmark measurements recorded in `benchmark_results.json` |
| `dense-embedding` | `hecbench-master/dense-embedding: dense_esuhm2` | `dense_esuhm`; `dense_esuhm2`; `dense_esuhm3` | partially migrated | dense_esuhm/dense_esuhm2 remain blocked on thread-dependent loop bounds; flat dense_esuhm3 is correct with monotonic prefix-offset runner input |
| `f16atomic` | `hecbench-master/f16atomic: f16AtomicOnGlobalMem` | `f16_atomic_f16` | skipped: frontend unsupported | CUDA wrapper and upstream `main.cu` copied for tracking; half2 atomicAdd path does not produce usable frontend MLIR |
| `f16max` | `hecbench-master/f16max: hmax<half2>` | `hmax_half2` | blocked before runner/lower | CUDA wrapper and upstream `main.cu` copied for tracking; current metadata runner cannot express half2 tensor pointers directly |
| `f16sp` | `hecbench-master/f16sp: scalarProductKernel_native_fp32` | `native_fp32` | blocked before runner/lower | CUDA wrapper, helper, and upstream `main.cu` copied for tracking; half2 input ABI plus shared `float2` reduction remain unsupported |
| `gemv` | `hecbench-master/gemv: gemv_quantized_int8` | `gemv_int8_quantized` | blocked before activation | existing extracted wrapper plus upstream `main.cu/kernels.h/simple_tensor.h` copied for tracking, but upstream launch configs must be preserved before making it runnable |
| `hadamard` | `hecbench-master/hadamard: fast_hadamard_transform_kernel` | `fast_hadamard_transform` | skipped: frontend unsupported | representative FP32 wrapper still hits cgeist frontend failures in helper array initialization and NVVM shuffle emission before usable frontend MLIR |
| `lut-gemm` | `hecbench-master/lut-gemm: _nqmv` | `nqmv64_fp16` | skipped: frontend unsupported | CUDA wrapper, required headers, and upstream driver/helper sources copied for tracking; half2 atomic accumulation path does not produce usable frontend MLIR |
| `vadd` | `hecbench-master/vadd: base_elementwise_add_kernel`, `vectorized_elementwise_add_kernel`, `tv_elementwise_add_kernel` | `binary_elementwise_f16_n` | migrated, correct | repaired base, manual fixed direct half, manual fixed vectorized mapping, and manual fixed TV-layout mapping active; benchmark measurements recorded in `benchmark_results.json` |
| `gelu` | `hecbench-master/gelu: gelu_bias_loop_base`, `gelu_bias_loop` | `gelu_bias_f16` | migrated, correct | includes scalar repaired path and optimized half2 CUDA baseline comparison; upstream `main.cu/reference.h` copied for tracking |
| `geglu` | `hecbench-master/geglu: geglu_scalar_repaired_kernel / geglu_kernel` | `geglu_scalar_repaired_f32`, `geglu_vec` | migrated, partial | scalar repaired path correct on both backends; vectorized path is TileLang-correct while Triton is blocked by non-power-of-two `tl.arange(0, 160)` emission |
| `groupnorm` | `hecbench-master/groupnorm: groupnorm_forward_kernel` | `forward_f32_accum_repaired` | blocked in lower | repaired frontend MLIR copied at upstream size; upstream `common.h/main.cu/reference.h` copied; pointer null checks now lower, blocked on local struct `memref2pointer` + LLVM field GEP/stores |
| `f8cast` | `hecbench-master/f8cast: ref_fp32_cvt_e4m3, ref_fp32_cvt_e5m2` | `f8cast_ref_e4m3_f32_u8`, `f8cast_ref_e5m2_f32_u8` | migrated, correct | reference E4M3 and E5M2 active; intrinsic variants copied for tracking but not activated |
| `quant_vllm` | `hecbench-master/quantVLLM: static_scaled_int8_quant_kernel`, `static_scaled_int8_azp_quant_kernel` | `quant_vllm_static_scaled_f32`, `quant_vllm_static_scaled_azp_f32` | migrated, correct | static scale with and without AZP active; upstream `main.cu/reference.h/utils.h` copied for dynamic variant tracking |
| `relu` | `hecbench-master/relu: Relu_impl1, Relu_impl2, ReluGrad_impl1, ReluGrad_impl2` | `relu_i8x4_i32`; `relu_grad_f16` | migrated, correct | int8-packed ReLU active; half ReluGrad impl1/impl2 active; benchmark measurements recorded in `benchmark_results.json` |
| `resnet-kernels` | `hecbench-master/resnet-kernels: kernel_512_one_128` | `kernel_512_one_128` | blocked before lower | CUDA wrapper and upstream kernel/util sources copied for tracking, but frontend MLIR is missing; later needs dynamic shared-memory tiled staging support |
| `reshapeKVCache` | `hecbench-master/reshapeKVCache: reshape_and_cache_kernel` | `reshape_f32_fp8` | migrated, correct | FP32 to FP8 cache reshape at upstream representative max point `num_tokens=1024`, `num_heads=32`, `head_size=128`, `block_size=32`, `x=8`; BF16 and other sweep points are not activated |
| `rotary` | `hecbench-master/rotary: unrolled_elementwise_kernel_for_multi_outputs` | `rotary_f32_direct` | migrated, correct | direct repaired two-output elementwise path active; generic lambda/thrust tuple launcher copied for tracking but not activated |
| `rmsnorm` | `hecbench-master/rmsnorm: rmsnorm_fwd_two_scan_kernel` | `rmsnorm_two_scan_f32` | migrated for TileLang, correct | copied with helper headers and upstream `main.cu/reference.h`; TileLang artifact generation and benchmark correctness pass; Triton remains blocked on local `tt.make_ptr` |
| `scan2` | `hecbench-master/scan2: ScanLargeArrays / prefixSum / blockAddition` | `scan_large_arrays_pipeline` | blocked before runner/lower | source copied for tracking; timed path is a custom multi-kernel shared-memory scan pipeline |
| `scatter` | `hecbench-master/scatter: scatter_kernel` | `scatter_sum_f32_flat` | migrated, correct | flat TensorInfo-repaired FP32 SUM scatter active; original TensorInfo path and upstream `main.cu` copied for tracking |
| `scatterAdd` | `hecbench-master/scatterAdd: scatterAdd2_kernel` | `scatter_add2_f32` | blocked before lower | CUDA wrapper and upstream `main.cu` copied for tracking, but frontend MLIR is missing; original blocker is dynamic shared-memory aliasing between float and int buffers |
| `softmax` | `hecbench-master/softmax: softMax` | `naive_f32` | migrated, correct | naive FP32 softmax active; optimized `softMax2` copied for tracking but not activated |
| `softmax-fused` | `hecbench-master/softmax-fused: scaled_masked_softmax_warp_forward` | `half_log2_7` | blocked in lower | copied at upstream recorded size with upstream `main.cu/reference.h`; blocked on vectorized half path represented as mismatched `llvm.getelementptr` element type |
| `softmax-online` | `hecbench-master/softmax-online: softmax_forward_online_kernel2` | `softmax_online2_f32` | blocked in lower | runtime `N/C` preserved at upstream `B*T=8192`, `V=50257`; kernel1/kernel3/baseline copied for tracking; blocked on thread-dependent `scf.for` normalization |
| `storeKVCache` | `hecbench-master/storeKVCache: store_kv_cache_256x1 / store_kv_cache_256x1_v4 / store_kv_cache_256x1_v2 / store_kv_cache_128x2` | `store_256x1`, `store_256x1_v4`, `store_256x1_v2`, `store_128x2` | migrated, correct | upstream scalar, aligned v4/v2, and 128x2 dispatch points active |
| `topk` | `hecbench-master/topk: radix_topk_one_block_kernel` | `topk_radix_f32` | blocked before lower | CUDA wrapper and headers copied for tracking, but frontend MLIR is missing; later needs CUB/radix workspace lowering |
| `unfold` | `hecbench-master/unfold: unfold_backward_elementwise_kernel` | `unfold_backward_i32_direct`, `unfold_backward_i32` | migrated, correct | direct repaired path and original 64x4 lambda-launch mapping active; metadata fixes `idx_dim = 0`, matching upstream `main.cu` |
| `upsample` | `hecbench-master/upsample: upsample_forward_kernel, upsample_backward_kernel, upsample_forward_kernel2, upsample_backward_kernel2` | `upsample_f32` | migrated, correct | scalar forward1/backward1 active; vectorized forward2/backward2 active with a fixed 16x16 launch |
| `winograd` | `hecbench-master/winograd: winograd_conv2d` | `conv2d_f32` | blocked before lower | CUDA wrapper, utils, and upstream `main.cu` copied for tracking, but frontend MLIR is missing; later needs local tile-array lowering |
| `word2vec` | `hecbench-master/word2vec: device_cbow` | `device_cbow` | blocked in lower | CUDA wrapper, helper, and upstream training sources copied for tracking; constant exp table, dynamic shared memory, barriers, warp reduction, and affine.for iter_args are not lowerable yet |
| `sgemm` | `LEETCUDA sgemm: sgemm_sliced_k_f32_kernel` | `sgemm_f32_mnk` | migrated | imported from legacy LeetCUDA cases, not HeCBench |
| `hgemm` | `LEETCUDA hgemm: hgemm_sliced_k_f16_kernel` | `hgemm_f16_mnk` | migrated | imported from legacy LeetCUDA cases, not HeCBench |

## Source-Level Variant Audit

These rows record the actual kernels or benchmark variants in each migrated
source directory, not just the implementation currently active in
`case.json`.

| Master case | Source variants checked | Migrated in `bench` | Still pending / not comparable yet |
| --- | --- | --- | --- |
| `attention` | `attention_kernel1`, `attention_kernel2`, `attention_kernel3`; fused block/warp/mixed reduce variants in `main.cu` | `attention_kernel1`, `attention_kernel2`, `attention_kernel3`; upstream `kernels.h/main.cu` copied for fused reduce tracking | Fused reduce variants not activated; independent `exp_sum` comparison for kernel1 is pending runner support |
| `adam` | `adam` mode0 FP32 path | `adam_f32` at upstream `vector_size=10000`, `time_step=200`; upstream `main.cu/reference.h` copied for tracking | Independent `m/v` output comparison pending runner support |
| `adamw` | fused 4-bit AdamW with packed int8 state, float2 parameter/gradient loads, per-block qscale updates, and CUB BlockReduce | `fused_4bit.cu`, `kernels.h`, and upstream `main.cu/reference.h` copied for tracking | Skipped because cgeist/PolygeistMem2Reg crashes on the CUB BlockReduce temporary path before MLIR is emitted |
| `attention-paged` | `paged_attention_v1_kernel` FP32 HEAD_SIZE=32/BLOCK_SIZE=16 path | `paged_v1_f32_h32` and upstream `main.cu/reference.h` copied for tracking; MLIR generated without affine raising | Needs local-array projection support in logits/dot-product scratch path |
| `attentionMultiHead` | `mha` FP32 path with CUB BlockReduce max/sum and extern shared query/logit buffers | `mha_f32` and upstream `main.cu/reference.h` copied for tracking | Skipped because cgeist crashes in PolygeistMem2Reg CUB BlockReduce temporary forwarding before usable frontend MLIR is emitted |
| `concat` | `concat` with upstream `nhead`/split-size sweep | `concat` for one run-bench size; upstream `main.cu/reference.h` copied for tracking | Additional upstream shape sweep sizes |
| `convolution1D` | basic `conv1d`; shared-memory `conv1d_tiled`; shared-memory caching `conv1d_tiled_caching`; FP64/FP32/INT16 and mask/block sweeps | basic FP32 `conv1d` active; upstream `main.cu` copied for tiled variant tracking | Tiled and tiled-caching variants not activated; FP64/INT16 and full mask/block sweep pending |
| `convolution3D` | `conv3d_s1`, `conv3d_s2`, `conv3d_s3`, `conv3d_s4`, and optional cuDNN path over three upstream size points | FP32 `conv3d_s1`, `conv3d_s2`, and `conv3d_s3` active; upstream `main.cu`/`conv3d_s4.cu` copied for layout-variant tracking | `conv3d_s4` and smaller size sweep points not activated; cuDNN library path excluded |
| `convolutionDeformable` | `modulated_deformable_im2col_gpu_kernel` | `im2col_f32` copied for tracking but no MLIR yet | Needs frontend artifact and then general affine.for iter_args lowering in deformable bilinear sampling |
| `convolutionSeparable` | `conv_rows`, `conv_cols` | copied and lowerable, upstream `main.cu/conv.cu/conv_gold.cu` copied for tracking; TileLang printable and correct at upstream size | Triton still needs local/shared memory promotion before printing |
| `dropout` | `fused_dropout_kernel` VEC1/VEC2/VEC4 variants | `fused_vec1`; `fused_vec2`; `fused_vec4` MLIR generated with `-raise-scf-to-affine`; upstream `main.cu` copied for tracking | Needs curand Philox/std::pair LLVM struct GEP handling; mask output comparison pending |
| `dwconv` | `k3_rawptr`; PackedTensorAccessor32 `k3_packed` | `k3_rawptr` active; `k3_packed.cu` copied for tracking | PackedTensorAccessor32 path not activated |
| `dwconv1d` | `kernel_forward` TimeX/RWKV forward path | `forward_f32` copied for tracking but no MLIR yet | Needs frontend artifact and then LLVM byte-GEP handling for float4 vectorized shared-memory load/store |
| `crossEntropy` | `loss_bwd` FP32 and half template specialization | `loss_bwd_f32`; `loss_bwd_f16`; upstream `main.cu`/`reference.h` copied for tracking | Half specialization active via standalone wrapper |
| `dense-embedding` | `dense_esuhm`, `dense_esuhm2`, `dense_esuhm3` | all three active; upstream `main.cu` copied for tracking | dense_esuhm/dense_esuhm2 need dynamic loop normalization; dense_esuhm3 runs with monotonic prefix-offset tensor generation |
| `f16atomic` | `f16AtomicOnGlobalMem` half2 atomic add | `f16_atomic_f16` and upstream `main.cu` copied for tracking | Skipped because the half2 atomicAdd path does not produce usable frontend MLIR |
| `f16max` | `hmax<half2>` byte-permutation max path; scalar half variant in upstream main | `hmax_half2.cu` and upstream `main.cu` copied for tracking | Needs half2 runner ABI and byte-level reinterpret-cast / GEP lowering support; replacing it with ordinary max would change the benchmark |
| `f16sp` | `scalarProductKernel_intrinsics`, `scalarProductKernel_native_fp32`, `scalarProductKernel_native2_fp32` | `native_fp32.cu`, `kernels.h`, and upstream `main.cu` copied for tracking | Needs half2 runner ABI, shared `float2` reduction/local promotion, and atomic result comparison |
| `f8cast` | `ref_fp32_cvt_e4m3`, `fp32_cvt_e4m3`, `ref_fp32_cvt_e5m2`, `fp32_cvt_e5m2` | `ref_fp32_cvt_e4m3`, `ref_fp32_cvt_e5m2`; upstream `kernels.h/main.cu` copied for remaining variant tracking | Intrinsic E4M3/E5M2 paths not activated |
| `gemv` | `gemv_fp16`, `gemv_quantized_int8`, `gemv_quantized_int4`; upstream Makefile runs size 16384 with `512x2`, `128x8`, `32x32` blocks | existing `gemv_int8_quantized.cu` plus upstream `main.cu/kernels.h/simple_tensor.h` copied for tracking | Current copied wrapper hardcodes 32x4 and is not activated; needs upstream launch-config preservation and LLVM struct-GEP lowering for vectorized reinterpret loads |
| `geglu` | `geglu_kernel` vectorized aligned load/store; scalar repaired surrogate | `geglu_scalar_repaired_kernel` and faithful `geglu_kernel` active at `dim_last=5120` | Triton for `geglu_vec` still needs non-power-of-two block-shape handling |
| `hadamard` | `fast_hadamard_transform_kernel` with launch-specialized chunks, shared-memory exchange, warp shuffles, float/half/bfloat16 variants | full source copied for tracking | Skipped as frontend unsupported; representative FP32 wrapper still fails before usable frontend MLIR |
| `gelu` | `gelu_bias_loop` vectorized half2; `gelu_bias_loop_base` scalar baseline | `gelu_bias_loop_base`, optimized half2 CUDA baseline comparison; upstream `main.cu/reference.h` copied for tracking | Direct vectorized half2 frontend IR still lowers through the repaired scalar-equivalent MLIR |
| `lut-gemm` | `_nqmv` and `_nqmv_bias` LUT-GEMM kernels with shared LUT, bitpacked weights, half math, and half2 atomic output accumulation | `nqmv64_fp16.cu` plus upstream driver/helper sources copied for tracking | Skipped because half2 atomic accumulation does not produce usable frontend MLIR; scalarizing accumulation would change the benchmark |
| `glu` | `glu_kernel` over multiple split dimensions | `glu_kernel` for one run-bench shape; upstream `main.cu/reference.h` copied for tracking | Full upstream split-dimension sweep |
| `groupnorm` | Direct cgeist forward path and repaired accumulation MLIR | repaired MLIR plus upstream `common.h/main.cu/reference.h` copied but not lowerable yet | Direct cgeist path has wrong accumulation IR; repaired path is blocked on local struct `memref2pointer`; later needs multi-output comparison |
| `layernorm` | `layernorm_forward_kernel0`, `layernorm_forward_kernel1`, `layernorm_forward_kernel2` | `forward0_f32` MLIR generated with `-raise-scf-to-affine`; upstream `main.cu/reference.h` copied for forward1/forward2 tracking | TileLang correct for `forward0_f32`; Triton remains blocked on local `tt.make_ptr`; forward1/forward2 wrappers pending |
| `layout` | `AoSKernel`, `SoAKernel` | `aos`, `soa`; upstream `main.cu` copied for tracking | - |
| `maxpool3d` | `maxpool3d` | `maxpool3d`; upstream `main.cu` copied for tracking | - |
| `moe` | `moeSoftmax` followed by `moeTopK`; upstream runs `num_tokens=32768`, `num_experts=384`, `topK=1/2/4/8` | `softmax_tpb256.cu`, `kernels.h`, `main.cu`, and `reference.h` copied for softmax/topk tracking | Skipped because softmax CUB BlockReduce is frontend unsupported; full two-kernel pipeline not activated |
| `moe-align` | `count_and_sort_expert_tokens_kernel` | `count_sort` and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine` | Needs thread-stride loop bound support and atomic rank assignment handling; `cumsum_buffer` comparison pending |
| `moe-sum` | `moe_sum_kernel` TOPK 2/3/4 and vec4 variants | `sum_topk2`, `sum_topk3`, `sum_topk4` active; upstream `kernels.h/main.cu` copied for vec4 tracking | Vec4 variants not activated |
| `nonzero` | `write_indices` with TensorDims by value; scalar-dims repaired equivalent | `write_indices_i64_scalar_dims` active; `write_indices_i64.cu` copied for original wrapper tracking | Original TensorDims by-value wrapper not activated |
| `attentionMergeState` | `merge_attn_states_kernel` FP32/FP16/BF16 paths | `merge_f32`; manual fixed `merge_f16`; manual fixed `merge_bf16`; upstream `main.cu/reference.h` copied for tracking | Independent `lse` output comparison pending runner support |
| `qkv` | `matmul_forward_kernel1`, cuBLAS path plus `add_bias`, `matmul_forward_kernel4`, cuBLASLt path | `add_bias` only; upstream `main.cu/common.h` copied into `qkv_add_bias` for tracking | Matmul kernels and library-backed paths |
| `permute` | `permute_kernel` for QKV layout transform | `permute_qkv`; upstream `main.cu` copied for tracking | - |
| `pool` | `KernelPool2DGrad` AvgPool NCHW path | `avgpool2d_grad_f32` active; upstream `main.cu/reference.h` copied for tracking | Runnable after local accumulator mem2reg and `scf.for` Triton printing; benchmark measurements recorded in `benchmark_results.json` |
| `quant3MatMul` | `VecQuant3MatMulKernel` base 3-bit quantized matmul | `vecquant3_f32`, `kernels.h`, and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine` | Needs affine.for iter_args handling for unpack/dequantize accumulation |
| `quantAQLM` | `Code1x16MatVec` with int4 codebook lookup, shared int4 staging, half2 reinterpret casts, and warp shuffle reduction | `code1x16_matvec.cu` and upstream `main.cu` copied for tracking | Skipped because the quantized half2 warp path crashes cgeist before usable frontend MLIR; scalar matvec rewrite would change the benchmark |
| `quantBnB` | `kQuantize` bitsandbytes-style quantization with BlockLoad/BlockStore helpers | `kquantize`, helper headers, and upstream `main.cu` copied for tracking but no MLIR yet | Needs frontend artifact and then handling for helper-object struct subindex forms |
| `quantVLLM` | `static_scaled_int8_quant_kernel`, `static_scaled_int8_azp_quant_kernel`, `dynamic_scaled_int8_quant_kernel`, `dynamic_scaled_int8_azp_quant_kernel` | static scaled kernels with and without AZP active; upstream `main.cu/reference.h/utils.h` copied for dynamic variant tracking | Dynamic quantization kernels not activated |
| `relu` | `ReluGrad_impl1`, `ReluGrad_impl2`, `Relu_impl1`, `Relu_impl2` | `Relu_impl1`, `Relu_impl2`; manual fixed `ReluGrad_impl1`, `ReluGrad_impl2`; upstream `main.cu/reference.h` copied for tracking | - |
| `resnet-kernels` | `kernel_512_one_128`, other 128/256 one/winograd kernels | `kernel_512_one_128` and upstream 128/256/util sources copied for tracking but no MLIR yet | Needs frontend artifact and then shared-memory tiled staging/dominance repair |
| `reshapeKVCache` | `reshape_and_cache_kernel` over FP32/BF16, `block_size=16/32`, `x=1/2/4/8` at upstream `1024x32x128` | FP32 `reshape_f32_fp8` representative point at `block_size=32`, `x=8` | BF16 and remaining sweep points not activated |
| `rotary` | Generic multi-output elementwise launcher; direct repaired two-output elementwise equivalent | `rotary_f32_direct` active; `rotary_f32.cu` and helper headers copied for original launcher tracking | Original lambda/thrust tuple launcher path not activated |
| `rmsnorm` | `rmsnorm_fwd_two_scan_kernel` with reduce/load/store helpers | `two_scan_f32` active; upstream `main.cu/reference.h` copied for tracking | TileLang correct at upstream size; Triton remains blocked on local `tt.make_ptr` |
| `scan2` | `ScanLargeArrays`, `prefixSum`, and `blockAddition` custom scan kernels orchestrated by a host pipeline | full source copied for tracking | Needs runner support for multi-kernel pipelines and lower support for shared-memory scan trees |
| `scatter` | FP32 SUM scatter with TensorInfo by value; flat repaired equivalent | `scatter_sum_f32_flat`; original TensorInfo path and upstream `main.cu` copied for tracking | Original TensorInfo by-value wrapper path not activated |
| `scatterAdd` | `scatterAdd_kernel`, optimized `scatterAdd2_kernel` | `scatter_add2_f32` copied for tracking but no MLIR yet | Needs frontend artifact and then handling for dynamic shared-memory aliasing |
| `silu` | `silu_forward_kernel`, `silu_forward_kernel2`, `silu_backward_kernel`, `silu_backward_kernel2`, `silu_backward_kernel3` | `silu_forward_kernel`, `silu_forward_kernel2`, `silu_backward_kernel`, `silu_backward_kernel2`, `silu_backward_kernel3`; upstream `main.cu/common.h/reference.h` copied into split dirs | - |
| `softmax` | `softMax` naive per-slice kernel; optimized `softMax2` cooperative-groups warp kernel | `softMax` as `naive_f32`; upstream `main.cu` copied for optimized path tracking | Optimized `softMax2` not activated |
| `softmax-fused` | `scaled_masked_softmax_warp_forward` half specialization | `half_log2_7` plus upstream `main.cu/reference.h` copied but not lowerable yet | Needs typed/byte-view handling for vectorized half load/store path |
| `softmax-online` | `softmax_forward_online_kernel`, `softmax_forward_online_kernel2`, `softmax_forward_online_kernel3`, `softmax_forward_baseline_kernel` | `softmax_forward_online_kernel2`; upstream `main.cu` copied for kernel1/kernel3/baseline tracking | Needs general AffineBoundAnalysis-backed `scf.for` handling for lane-strided loops |
| `storeKVCache` | `store_kv_cache_256x1`, `store_kv_cache_256x1_v4`, `store_kv_cache_256x1_v2`, `store_kv_cache_128x2` | all four variants active; `kernels.h/main.cu` copied for provenance tracking | None |
| `tensorAccessor` | `raw_accessor_kernel`, `tensor_packed_accessor_kernel` | `raw_accessor_kernel`; packed accessor source and upstream `main.cu` copied for tracking | PackedTensorAccessor path not activated |
| `topk` | `radix_topk_one_block_kernel` through `topk_radix` | `topk_radix_f32` copied for tracking but no MLIR yet | Needs frontend artifact and templated radix/CUB workspace lowering; `topk_out` comparison pending |
| `unfold` | `unfold_backward_elementwise_kernel` via lambda launcher; direct repaired equivalent | `backward_i32_direct`, `backward_i32` active | None |
| `upsample` | `upsample_forward_kernel`, `upsample_forward_kernel2`, `upsample_backward_kernel`, `upsample_backward_kernel2` | `forward1`, `backward1`, `forward2`, `backward2`; upstream `main.cu` copied for vectorized variant tracking | None |
| `vadd` | `base_elementwise_add_kernel`, `vectorized_elementwise_add_kernel`, `tv_elementwise_add_kernel` | repaired `base_elementwise_add_kernel`; manual fixed direct half frontend; manual fixed vectorized launch mapping; manual fixed TV-layout launch mapping; upstream `main.cu` copied for variant tracking | None |
| `winograd` | `winograd_conv2d` F(2x2,3x3) path | `conv2d_f32` and upstream `main.cu` copied for tracking but no MLIR yet | Needs frontend artifact and local scalar-array/tile-array lowering |
| `word2vec` | `device_cbow` CBOW training kernel with negative sampling | `device_cbow.cu`, `cbow.cu`, `word2vec.cu` copied for tracking | Needs constant global, dynamic shared-memory, barrier, warp-reduction, and affine.for iter_args lowering |
| `LEETCUDA sgemm` | `sgemm_sliced_k_f32_kernel` from legacy LeetCUDA cases | `sliced_k_f32` | - |
| `LEETCUDA hgemm` | `hgemm_sliced_k_f16_kernel` from legacy LeetCUDA cases | `sliced_k_f16` | - |

## Full Backlog

| Master case | Active implementations | Unsupported / diagnosed implementations | bench status |
| --- | --- | --- | --- |
| `adam` | `adam_f32` / `adam` / `correct` | - | migrated as `adam_f32`; upstream `main.cu/reference.h` copied |
| `adamw` | - | `fused_4bit` / `fused_4bit_kernel` | skipped: cgeist/PolygeistMem2Reg crashes on CUB BlockReduce temporary path with `replacement->val.getType() == elType`; keep as ML optimizer backlog, do not count in current migration |
| `addBiasQKV` | - | `add_bias_qkv_fp8_bf16` / `FP8TrtAddQKVBiasKernel` | blocked: upstream `main.cu` copied for tracking, frontend/cgeist FP8/BF16 temporary handling blocker |
| `addBiasResidualLayerNorm` | - | `post_ln_v1_f32` / `addBiasResidualPostLayerNorm` | blocked: upstream `main.cu/reference.h` copied for tracking, lower currently stops on dynamic `affine.parallel` launch bounds before local-cache/warp-reduce lowering |
| `attention` | `kernel1_f32` / `attention_kernel1` / `correct`; `kernel2_f32` / `attention_kernel2` / `correct`; `kernel3_f32` / `attention_kernel3` / `correct` | `fused_block_reduce`; `fused_warp_reduce`; `fused_mixed_reduce` | standalone kernels migrated; fused reduce modes copied for tracking but not activated |
| `attention-paged` | - | `paged_v1_f32_h32` / `paged_attention_v1_kernel` | blocked: upstream `main.cu/reference.h` copied for tracking; MLIR generated without affine raising; paged-attention local-array projection pending |
| `attentionMergeState` | `merge_f32` / `merge_attn_states_kernel` / `correct`; `merge_f16` / `merge_attn_states_kernel<half>` / `correct`; `merge_bf16` / `merge_attn_states_kernel<__nv_bfloat16>` / `correct` | - | half/bfloat16 variants use manual fixed MLIR that preserves the upstream pack/thread mapping while scalarizing the 128-bit pack body |
| `attentionMultiHead` | - | `mha_f32` / `mha` | skipped: frontend unsupported; cgeist/PolygeistMem2Reg crashes on CUB BlockReduce temporary forwarding with or without `-raise-scf-to-affine` |
| `concat` | `concat` / `concat` / `correct` | upstream shape sweep not fully covered | migrated as `concat` for one run-bench size; upstream `main.cu/reference.h` copied |
| `convolution1D` | `conv1d_f32` / `conv1d` / `correct` | `conv1d_tiled`; `conv1d_tiled_caching`; FP64/INT16 and full mask/block sweep | basic FP32 `conv1d` migrated; tiled variants copied for tracking but not activated |
| `convolution3D` | `conv3d_s1` / `conv3d_s1` / `correct`; `conv3d_s2` / `conv3d_s2` / `correct`; `conv3d_s3` / `conv3d_s3` / `correct` | `conv3d_s4`; smaller size sweep points | basic FP32 s1/s2/s3 grid layouts migrated; s4 copied for tracking but not activated |
| `convolutionDeformable` | - | `im2col_f32` / `modulated_deformable_im2col_gpu_kernel` | blocked: copied for tracking, missing frontend MLIR; affine.for iter_args sampling path pending |
| `convolutionSeparable` | `conv-rows` / `conv_rows` / `correct`; `conv-cols` / `conv_cols` / `correct` | - | TileLang correct at upstream size via shared `T.alloc_shared`; Triton printer still fails on local `tt.make_ptr` |
| `crossEntropy` | `loss_bwd_f32` / `loss_bwd` / `correct` | `loss_bwd_f16` / `loss_bwd<__half, __half>` | FP32 and half migrated; half uses upstream input distribution and tolerance |
| `dense-embedding` | `dense_esuhm3` / `dense_esuhm3` / `correct`; `dense_esuhm2` / `dense_esuhm2` / blocked | `dense_esuhm` / `dense_esuhm` / blocked | dense_esuhm/dense_esuhm2 lower fail on thread-dependent loop bounds; flat dense_esuhm3 is active and correct |
| `dropout` | - | `fused_vec1`; `fused_vec2`; `fused_vec4` / `fused_dropout_kernel` | blocked: all three MLIR files generated with `-raise-scf-to-affine`; curand/std::pair lowering pending |
| `dwconv` | `k3_rawptr` / `conv_depthwise2d_forward_kernel` / `correct` | `k3_packed` / `conv_depthwise2d_forward_kernel` | rawptr path migrated; packed accessor variant copied for tracking but not activated |
| `dwconv1d` | - | `forward_f32` / `kernel_forward` | blocked: copied for tracking, missing frontend MLIR; float4 byte-GEP path pending |
| `f16atomic` | - | `f16_atomic_f16` / `f16AtomicOnGlobalMem` | skipped: frontend unsupported; half2 atomicAdd path does not produce usable frontend MLIR |
| `f16max` | - | `hmax_half2` / `hmax<half2>` | blocked: upstream `main.cu` copied for tracking, half2 pointer ABI and byte reinterpret-cast lowering pending |
| `f16sp` | - | `scalarProductKernel_intrinsics`; `scalarProductKernel_native_fp32`; `scalarProductKernel_native2_fp32` | blocked: upstream `main.cu` copied for tracking; half2 ABI, shared reduction, and atomic result handling pending |
| `f8cast` | `ref_e4m3` / `ref_fp32_cvt_e4m3` / `correct`; `ref_e5m2` / `ref_fp32_cvt_e5m2` / `correct` | `intrinsic_e4m3` / `fp32_cvt_e4m3`; `intrinsic_e5m2` / `fp32_cvt_e5m2` | reference E4M3/E5M2 migrated; intrinsic variants copied for tracking but not activated |
| `geglu` | `geglu_scalar_repaired` / `geglu_kernel` / `correct`; `geglu_vec` / `geglu_kernel` / `TileLang correct, Triton failed` | - | scalar repaired and vectorized paths migrated at recorded `dim_last=5120`; vector path preserves upstream 160-thread layout |
| `gelu` | `base_half_type_repaired` / `gelu_bias_loop_base` / `correct`; `optimized_half2` / `gelu_bias_loop` / `correct` | direct `base_half` frontend path; upstream `base_half_f32_compile.cu` | migrated as `gelu` scalar repaired plus optimized half2 comparison; upstream `main.cu/reference.h` copied |
| `gemv` | - | `gemv_int8_quantized` / `gemv_quantized_int8` | blocked: upstream source copied for tracking; existing wrapper hardcodes non-upstream 32x4 launch and vectorized reinterpret lowering is pending |
| `glu` | `glu` / `glu_kernel` / `correct` | upstream split-dimension sweep not fully covered | migrated as `glu` for one run-bench shape; upstream `main.cu/reference.h` copied |
| `groupnorm` | `forward_f32_accum_repaired` / `groupnorm_forward_kernel` / `correct` | `forward_f32`; `groupnorm_forward_kernel2`; `groupnorm_backward_kernel` | blocked: upstream `common.h/main.cu/reference.h` copied, lower fails on local struct `memref2pointer` + LLVM field GEP/stores |
| `hadamard` | - | `fast_hadamard_transform` / `fast_hadamard_transform_kernel` | skipped: frontend unsupported; helper array initialization and NVVM shuffle emission fail before usable frontend MLIR |
| `layernorm` | `forward0_f32` / `layernorm_forward_kernel0` / `correct` | `forward1_f32` / `layernorm_forward_kernel1`; `forward2_f32` / `layernorm_forward_kernel2` | TileLang correct for `forward0_f32`; Triton remains blocked on local `tt.make_ptr`; forward1/forward2 still tracking-only |
| `layout` | `aos` / `AoSKernel` / `correct`; `soa` / `SoAKernel` / `correct` | - | migrated; upstream `main.cu` copied |
| `lut-gemm` | - | `nqmv64_fp16` / `_nqmv` | skipped: frontend unsupported; half2 atomic accumulation path does not produce usable frontend MLIR |
| `maxpool3d` | `maxpool3d` / `maxpool3d` / `correct` | - | migrated; upstream `main.cu` copied |
| `moe` | - | `softmax_tpb256` / `moeSoftmax`; `topk_tpb256` / `moeTopK` | skipped: frontend unsupported; CUB BlockReduce softmax crashes frontend lowering and full softmax+topk pipeline is not activated |
| `moe-align` | - | `count_sort` / `count_and_sort_expert_tokens_kernel` | blocked: MLIR generated with `-raise-scf-to-affine`; thread-stride loop bound and atomic handling pending |
| `moe-sum` | `sum_topk2` / `moe_sum_kernel` / `correct`; `sum_topk3` / `moe_sum_kernel` / `correct`; `sum_topk4` / `moe_sum_kernel` / `correct` | `sum_vec4_topk2`; `sum_vec4_topk3`; `sum_vec4_topk4` | scalar TOPK=3/4 keep the upstream reduction loop |
| `nonzero` | `write_indices_i64_scalar_dims` / `write_indices` / `correct` | `write_indices_i64` / `write_indices` | scalar-dims repaired path migrated; original TensorDims wrapper copied for tracking but not activated |
| `permute` | `permute_qkv` / `permute_kernel` / `correct` | - | migrated as `permute`; upstream `main.cu` copied |
| `pool` | `avgpool2d_grad_f32` / `KernelPool2DGrad` / `correct` | - | migrated; correct at upstream size, benchmark measurements recorded in `benchmark_results.json` |
| `qkv` | `add_bias` / `add_bias` / `correct` | `matmul_forward_kernel1`; `matmul_forward_kernel4`; cuBLAS/cuBLASLt paths | migrated as `qkv_add_bias` only; upstream `main.cu/common.h` copied for tracking |
| `quant3MatMul` | - | `vecquant3_f32` / `VecQuant3MatMulKernel` | blocked: MLIR generated with `-raise-scf-to-affine`; 3-bit unpack/dequantize iter_args pending |
| `quantAQLM` | - | `code1x16_matvec` / `Code1x16MatVec` | skipped: frontend unsupported; cgeist crashes on quantized half2 codebook / warp shuffle path |
| `quantBnB` | - | `kquantize` / `kQuantize` | blocked: upstream `main.cu` copied for tracking, missing frontend MLIR; BlockLoad/BlockStore helper-object subindex pending |
| `quantVLLM` | `static_scaled_f32` / `static_scaled_int8_quant_kernel` / `correct`; `static_scaled_azp` / `static_scaled_int8_azp_quant_kernel` / `correct` | `dynamic_scaled`; `dynamic_scaled_azp` | static scale with and without AZP migrated; dynamic variants not activated |
| `relu` | `relu_i8x4` / `Relu_impl1` / `correct`; `relu_vmaxs4` / `Relu_impl2` / `correct`; `relu_grad_impl1` / `ReluGrad_impl1` / `correct`; `relu_grad_impl2` / `ReluGrad_impl2` / `correct` | - | half ReluGrad variants use manual fixed MLIR because the half2/float4 frontend path is scalarized for TileLift validation; impl2 is flattened to a 1D contiguous layout by layout assignment |
| `reshapeKVCache` | `reshape_f32_fp8` / `reshape_and_cache_kernel` / `correct` | BF16 and remaining `block_size`/`x` sweep points | FP32 representative point uses upstream `num_tokens=1024`, `num_heads=32`, `head_size=128`, `block_size=32`, `x=8` |
| `resnet-kernels` | - | `kernel_512_one_128` / `kernel_512_one_128` | blocked: upstream 128/256/util sources copied for tracking, missing frontend MLIR; shared-memory tiled staging pending |
| `rmsnorm` | `two_scan_f32` / `rmsnorm_fwd_two_scan_kernel` / `correct` | - | migrated for TileLang; benchmark correctness passes after the 1D reduce layout fix; Triton remains blocked on local `tt.make_ptr` |
| `rotary` | `rotary_f32_direct` / `unrolled_elementwise_kernel_for_multi_outputs` / `correct` | `rotary_f32` / `unrolled_elementwise_kernel_for_multi_outputs` | direct repaired path migrated; original generic launcher copied for tracking but not activated |
| `scan` | - | `scan_i32_128` / `scan<int, 128> / scan_bcao<int, 128>` | blocked: upstream `main.cu` copied for tracking, lower stops on shared-memory scan tree lowered through `scf.while`/barrier |
| `scan2` | - | `scan_large_arrays_pipeline` / `ScanLargeArrays, prefixSum, blockAddition` | blocked: copied for tracking, custom multi-kernel shared-memory scan pipeline needs runner and lower support |
| `scatter` | `scatter_sum_f32_flat` / `scatter_kernel` / `correct` | `scatter_kernel` / `scatter_kernel` | migrated as flat repaired path; original TensorInfo source copied for tracking |
| `scatterAdd` | - | `scatter_add2_f32` / `scatterAdd2_kernel` | blocked: upstream `main.cu` copied for tracking, missing frontend MLIR; dynamic shared-memory aliasing pending |
| `silu` | `forward` / `silu_forward_kernel` / `correct`; `forward2` / `silu_forward_kernel2` / `correct`; `backward` / `silu_backward_kernel` / `correct`; `backward2` / `silu_backward_kernel2` / `correct`; `backward3` / `silu_backward_kernel3` / `correct` | - | migrated as `silu_forward` and `silu_backward`; upstream `main.cu/common.h/reference.h` copied into split dirs |
| `softmax` | `naive_f32` / `softMax` / `correct` | `optimized_softmax2` / `softMax2` | naive path migrated; optimized warp kernel copied for tracking but not activated |
| `softmax-fused` | - | `half_log2_7` / `scaled_masked_softmax_warp_forward` | blocked: upstream `main.cu/reference.h` copied, lower fails on mismatched `llvm.getelementptr` element type |
| `softmax-online` | `online2_f32` / `softmax_forward_online_kernel2` / `correct` | `online1_f32` / `softmax_forward_online_kernel`; `online3_f32` / `softmax_forward_online_kernel3`; `baseline_f32` / `softmax_forward_baseline_kernel` | blocked: variants copied for tracking, not lowerable yet |
| `storeKVCache` | `store_256x1` / `store_kv_cache_256x1` / `correct`; `store_256x1_v4` / `store_kv_cache_256x1_v4` / `correct`; `store_256x1_v2` / `store_kv_cache_256x1_v2` / `correct`; `store_128x2` / `store_kv_cache_128x2` / `correct` | - | migrated scalar 256x1, aligned v4/v2, and 128x2 paths |
| `tensorAccessor` | `raw` / `raw_accessor_kernel` / `correct` | `packed_accessor` / `tensor_packed_accessor_kernel` | migrated as `tensorAccessor` raw only; packed accessor source copied for tracking |
| `tensorT` | `tensor_transpose` / `tensor_transpose` / `correct` | - | migrated with fixed upstream shape/stride metadata; TileLang repeat=1 correctness passes at upstream size, speedup 0.946x |
| `topk` | - | `topk_radix_f32` / `radix_topk_one_block_kernel` | blocked: copied for tracking, missing frontend MLIR; templated radix/CUB path pending |
| `unfold` | `backward_i32_direct` / `unfold_backward_elementwise_kernel` / `correct`; `backward_i32` / `unfold_backward_elementwise_kernel` / `correct` | None | direct repaired path and original 64x4 lambda-launch mapping migrated |
| `upsample` | `forward1` / `upsample_forward_kernel` / `correct`; `backward1` / `upsample_backward_kernel` / `correct`; `forward2` / `upsample_forward_kernel2` / `correct`; `backward2` / `upsample_backward_kernel2` / `correct` | None | scalar forward/backward migrated; vectorized forward2/backward2 use manual fixed MLIR with a fixed 16x16 launch |
| `vadd` | `base_f16_type_repaired` / `base_elementwise_add_kernel` / `correct`; `base_direct_half_frontend` / `base_elementwise_add_kernel` / `correct`; `vectorized_elementwise_add` / `vectorized_elementwise_add_kernel` / `correct`; `tv_elementwise_add` / `tv_elementwise_add_kernel` / `correct` | None | direct half, vectorized, and TV-layout variants use manual fixed MLIR because cgeist half/half2 frontend output is not semantically usable; vectorized mapping is flattened to a 1D contiguous layout by layout assignment |
| `winograd` | - | `conv2d_f32` / `winograd_conv2d` | blocked: upstream `main.cu` copied for tracking, missing frontend MLIR; local tile-array lowering pending |
| `word2vec` | - | `device_cbow` / `device_cbow` | blocked: upstream training sources copied for tracking, constant exp table plus dynamic shared-memory CBOW training loop is not lowerable yet |
