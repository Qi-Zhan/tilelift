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
| `adam/case.json` | `hecbench_new_adam` | `adam_f32` |  | Benchmark size is set to `vector_size=100000`, `time_step=200` to reduce launch-overhead skew. The wrapper keeps vector_size and time_step as runtime scalar arguments; it only removes host allocation, CPU reference, repeat loop, validation, and timing. The runner compares all mutable outputs, including p/m/v. |
| `adamw/case.json` | `hecbench_new_adamw` | `fused_4bit` | unsupported: cgeist CUB BlockReduce | cgeist/PolygeistMem2Reg crashes on the preserved CUB BlockReduce temporary path. |
| `attention/case.json` | `hecbench_new_attention` | `kernel1_f32` |  | The runner compares both mutable outputs, dot_product and atomic exp_sum. Metadata initializes exp_sum to zero and uses the upstream key/query random range. |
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
| `convolutionDeformable/case.json` | `hecbench_new_convolutionDeformable` | `im2col_f32` |  | Copied for migration tracking. The preserved deformable sampling path still needs frontend MLIR and later affine.for iter_args lowering. |
| `convolutionSeparable/case.json` | `hecbench_new_convolution_separable` | `conv-rows` | tilelang_correct | TileLang now prints the surviving shared local `tt.make_ptr` as `T.alloc_shared`; formal upstream-size retest is correct but slower. Triton still fails on surviving local `tt.make_ptr`. |
| `convolutionSeparable/case.json` | `hecbench_new_convolution_separable` | `conv-cols` | tilelang_correct | TileLang now prints the surviving shared local `tt.make_ptr` as `T.alloc_shared`; formal upstream-size retest is correct but slower. Triton still fails on surviving local `tt.make_ptr`. |
| `crossEntropy/case.json` | `hecbench_new_cross_entropy` | `loss_bwd_f16` |  | Manual fixed MLIR preserves the upstream half specialization's explicit half arithmetic before f32 exp accumulation. |
| `dense-embedding/case.json` | `hecbench_new_dense_embedding` | `dense_esuhm` | blocked_lower_thread_dependent_loop_bound | Matches the original strided embedding loop and fails in lower-to-tile-ir with 'tilelift lower requires scalar loop bounds'. |
| `dense-embedding/case.json` | `hecbench_new_dense_embedding` | `dense_esuhm2` | blocked_lower_thread_dependent_loop_bound | Artifact generation currently fails in lower-to-tile-ir with 'tilelift lower requires scalar loop bounds' on the thread-dependent embedding loop. |
| `dense-embedding/case.json` | `hecbench_new_dense_embedding` | `dense_esuhm3` | migrated, correct | Flat embedding variant now has active MLIR and generated Triton/TileLang artifacts; runner uses monotonic prefix-offset tensor initialization. |
| `dropout/case.json` | `hecbench_new_dropout` | `fused_vec1` |  | Copied for migration tracking. |
| `dropout/case.json` | `hecbench_new_dropout` | `fused_vec2` |  | Vectorized VEC2 dropout path. The wrapper uses !state instead of state ^= 1 to avoid a Polygeist bool xor type mismatch while preserving the upstream toggle semantics. |
| `dropout/case.json` | `hecbench_new_dropout` | `fused_vec4` |  | Vectorized VEC4 dropout path. The wrapper uses !state instead of state ^= 1 to keep it aligned with VEC2, though the VEC4 branch does not use the toggle path. |
| `dwconv/case.json` | `hecbench_new_dwconv` | `k3_packed` | migrated, correct | PackedTensorAccessor32 wrapper active; CUDA source preserves the upstream accessor ABI, while generated artifacts use the equivalent contiguous raw-pointer indexing. Repeat=1 check: Triton 1.450x, TileLang 0.112x. |
| `dwconv1d/case.json` | `hecbench_new_dwconv1d` | `forward_f32` |  | Copied for migration tracking. The original unsupported diagnosis is LLVM byte GEPs from float4 reinterpret load/store paths. |
| `f16atomic/case.json` | `hecbench_new_f16atomic` | `f16_atomic_f16` | unsupported: cgeist half2 atomic | half2 atomicAdd path does not produce usable frontend MLIR. |
| `f16max/case.json` | `hecbench_new_f16max` | `hmax_half2` | unsupported: `__byte_perm` half2 lane selection | Upstream half2 max depends on `__byte_perm` plus byte reinterpret-cast/GEP lowering. |
| `f16sp/case.json` | `hecbench_new_f16sp` | `native_fp32` | unsupported: half2 shared reduction |  |
| `f8cast/case.json` | `hecbench_new_f8cast` | `intrinsic_e4m3` | migrated, runtime_failed | native E4M3 intrinsic active and artifact generated; current A800/Triton target rejects fp8e4nv at runtime compile. |
| `f8cast/case.json` | `hecbench_new_f8cast` | `intrinsic_e5m2` | migrated, correct | native E5M2 intrinsic active; Triton uses torch/tl float8_e5m2 views and matches CUDA intrinsic within 1 byte. Repeat=1 check: Triton 1.761x; TileLang missing. |
| `geglu/case.json` | `hecbench_new_geglu` | `geglu_vec` | migrated, correct | Vectorized layout active at `dim_last=5120` with `BLOCK_DIM_X=128`, keeping power-of-two Triton block shapes; repeat=1 check: Triton 1.006x, TileLang 0.728x. |
| `gemv/case.json` | `hecbench_new_gemv` | `gemv_int8_quantized` | unsupported: cgeist vectorized reinterpret path |  |
| `groupnorm/case.json` | `hecbench_new_groupnorm` | `forward_f32_accum_repaired` | blocked_lower_local_struct_memref2pointer | Uses the repaired frontend MLIR from hecbench-master, because the direct cgeist MLIR loses scalar accumulation semantics. Artifact generation now gets past the LLVM pointer null checks for optional mean/rstd outputs and fails on a thread-local struct alloca lowered through polygeist.memref2pointer plus LLVM field GEP/stores. |
| `layernorm/case.json` | `hecbench_new_layernorm` | `forward0_f32` | tilelang_correct | Copied for migration tracking. The missing reduce.cuh/utils.cuh helpers were restored from the sibling rmsnorm source. The wrapper avoids common.h host-only benchmark helpers and lowers __stcs(float*) to an ordinary float store for frontend MLIR generation. TileLang artifact generation and benchmark correctness pass; Triton remains blocked on local `tt.make_ptr`. |
| `layernorm/case.json` | `hecbench_new_layernorm` | `forward1_f32` | blocked_lower_cooperative_groups_ir | cgeist emits frontend MLIR, but cooperative_groups expands into helper-object struct state, NVVM thread/shuffle builtins, and struct GEPs that TileLift lower does not currently support. |
| `layernorm/case.json` | `hecbench_new_layernorm` | `forward2_f32` | blocked_lower_cooperative_groups_ir | same lower blocker as forward1; computes variance as mean(x**2)-mean(x)**2. |
| `lut-gemm/case.json` | `hecbench_new_lut_gemm` | `nqmv64_fp16` | unsupported: cgeist half2 atomic | half2 atomic accumulation path does not produce usable frontend MLIR. |
| `moe/case.json` | `hecbench_new_moe` | `softmax_tpb256` | unsupported: cgeist CUB BlockReduce | CUB BlockReduce path crashes frontend lowering. |
| `moe/case.json` | `hecbench_new_moe` | `topk_tpb256` | unsupported: pipeline depends on unsupported softmax | softmax + topk two-kernel path; softmax stage is unsupported due to cgeist CUB BlockReduce failure. |
| `moe-align/case.json` | `hecbench_new_moe_align` | `count_sort` |  | Copied for migration tracking. MLIR generated with -raise-scf-to-affine. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_topk3` | migrated, correct | Scalar TOPK=3 path active with implementation-local `topk=3` metadata; MLIR keeps the upstream reduction loop shape. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_topk4` | migrated, correct | Scalar TOPK=4 path active with implementation-local `topk=4` metadata; MLIR keeps the upstream reduction loop shape. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_vec4_topk2` | migrated, correct | Vec4 TOPK=2 path active; CUDA source preserves upstream `float4` reinterpret layout, while MLIR/artifacts use equivalent contiguous scalarized 4-lane loads/stores. Repeat=1 check: Triton 0.765x, TileLang 0.997x. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_vec4_topk3` | migrated, correct | Vec4 TOPK=3 path active; CUDA source preserves upstream `float4` reinterpret layout, while MLIR/artifacts use equivalent contiguous scalarized 4-lane loads/stores. Repeat=1 check: Triton 0.786x, TileLang 0.980x. |
| `moe-sum/case.json` | `hecbench_new_moe_sum` | `sum_vec4_topk4` | migrated, correct | Vec4 TOPK=4 path active; CUDA source preserves upstream `float4` reinterpret layout, while MLIR/artifacts use equivalent contiguous scalarized 4-lane loads/stores. Repeat=1 check: Triton 0.815x, TileLang 0.985x. |
| `nonzero/case.json` | `hecbench_new_nonzero` | `write_indices_i64` | migrated, correct | Original TensorDims by-value wrapper active; generated artifacts use equivalent scalar-dims indexing. Repeat=1 check: Triton 0.983x, TileLang 0.994x. |
| `quant3MatMul/case.json` | `hecbench_new_quant3MatMul` | `vecquant3_f32` |  | Copied for migration tracking. MLIR generated with -raise-scf-to-affine. The remaining blocker is affine.for iter_args in the 3-bit unpack/dequantize accumulation loop. |
| `quantAQLM/case.json` | `hecbench_new_quantAQLM` | `code1x16_matvec` | unsupported: cgeist half2 warp path | int4 + half2 warp path crashes cgeist before usable frontend MLIR. |
| `quantBnB/case.json` | `hecbench_new_quantBnB` | `kquantize` | unsupported: cgeist CUB helper-object path | Copied for migration tracking. The original unsupported diagnosis is Polygeist subindex over BlockLoad/BlockStore helper-object structs. |
| `quant_vllm/case.json` | `hecbench_new_quant_vllm` | `static_scaled_azp` | migrated, correct | Static-scale AZP path active with upstream `azp=54`; MLIR preserves round-to-int32, add-AZP, then int8 clamp semantics. |
| `quant_vllm/case.json` | `hecbench_new_quant_vllm` | `dynamic_scaled` | unsupported: cgeist CUB BlockReduce | preserved upstream dynamic-scale CUB BlockReduce path fails before usable frontend MLIR is emitted |
| `quant_vllm/case.json` | `hecbench_new_quant_vllm` | `dynamic_scaled_azp` | unsupported: cgeist CUB BlockReduce | preserved upstream dynamic-scale AZP CUB BlockReduce path fails before usable frontend MLIR is emitted |
| `relu/case.json` | `hecbench_new_relu` | `relu_grad_impl1` |  | Manual fixed MLIR expresses the ReluGrad element semantics while preserving the upstream two-elements-per-thread launch mapping. |
| `relu/case.json` | `hecbench_new_relu` | `relu_grad_impl2` |  | Manual fixed MLIR expresses the ReluGrad element semantics while preserving the upstream eight-elements-per-thread launch mapping. |
| `resnet-kernels/case.json` | `hecbench_new_resnet_kernels` | `kernel_512_one_128` |  | Copied for migration tracking. The original unsupported diagnosis is SSA dominance failure from dynamic shared-memory tiled staging. |
| `scan2/case.json` | `hecbench_new_scan2` | `scan_large_arrays_pipeline` | not_activated | multi-kernel scan pipeline |
| `scatterAdd/case.json` | `hecbench_new_scatterAdd` | `scatter_add2_f32` |  | Copied for migration tracking. The original unsupported diagnosis is dynamic shared-memory aliasing between float and int buffers. |
| `softmax/case.json` | `hecbench_new_softmax` | `optimized_softmax2` | not_activated |  |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `online2_f32` | blocked_lower_thread_dependent_scf_for | Artifact generation currently fails in lower-to-tile-ir on scf.for with a thread-dependent lower bound: for (i = laneId; i < C; i += warpSize). This should be handled by a general AffineBoundAnalysis-backed scf.for normalization, not by specializing C or adding a softmax-specific rule. |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `online1_f32` | not_activated |  |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `online3_f32` | not_activated |  |
| `softmax-online/case.json` | `hecbench_new_softmax_online` | `baseline_f32` | not_activated |  |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_256x1` |  | Upstream dispatch reaches store_kv_cache_256x1 when item_size=4. The runner compares both mutable cache outputs, k_cache and v_cache. |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_256x1_v4` | migrated, correct | Upstream aligned v4 dispatch active at `kv_*_stride=128`; generated IR expresses the `ulong4` copy as four scalar `uint64` stores per lane. |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_256x1_v2` | migrated, correct | Upstream aligned v2 dispatch active at `kv_*_stride=64`; generated IR expresses the `ulong2` copy as two scalar `uint64` stores per lane. |
| `storeKVCache/case.json` | `hecbench_new_storeKVCache` | `store_128x2` | migrated, correct | Upstream 128x2 dispatch shape active with `num_items=2`; each warp copies K on lanes 0-15 and V on lanes 16-31. |
| `topk/case.json` | `hecbench_new_topk` | `topk_radix_f32` | unsupported: cgeist CUB radix path | cgeist crashes before producing usable frontend MLIR for the preserved CUB radix TopK helper path. |
| `unfold/case.json` | `hecbench_new_unfold` | `backward_i32` | migrated, correct | Manual fixed MLIR preserves the upstream 64-thread, 4-elements-per-thread launch mapping. Metadata fixes `idx_dim = 0`, matching upstream `main.cu`. |
| `upsample/case.json` | `hecbench_new_upsample` | `forward2` | migrated, correct | Manual fixed MLIR preserves the upstream vectorized 2D launch with a fixed 16x16 block and scalarizes the float2 stores into four scalar stores. |
| `upsample/case.json` | `hecbench_new_upsample` | `backward2` | migrated, correct | Manual fixed MLIR preserves the upstream vectorized 2D launch with a fixed 16x16 block and scalarizes the float2 loads into four scalar loads. |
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
| `attention` | `hecbench-master/attention: attention_kernel1`, `attention_kernel2`, `attention_kernel3` | `attention_kernel_f32` | migrated, correct | standalone naive kernels active; fused reduce variants copied for tracking; runner compares `kernel1` dot_product and atomic `exp_sum` with upstream-compatible initialization |
| `adam` | `hecbench-master/adam: adam` | `adam_f32` | migrated, correct | benchmarked at `vector_size=100000`, `time_step=200` to reduce launch-overhead skew; upstream `main.cu/reference.h` copied; runner compares `p/m/v` |
| `adamw` | `hecbench-master/adamw: fused_4bit_kernel` | `fused_4bit` | unsupported: cgeist CUB BlockReduce | CUDA wrapper, kernel header, and upstream `main.cu/reference.h` copied for tracking; CUB BlockReduce on packed 4-bit state crashes PolygeistMem2Reg with `replacement->val.getType() == elType` |
| `attention-paged` | `hecbench-master/attention-paged: paged_attention_v1_kernel` | `paged_v1_f32_h32` | blocked in lower | CUDA wrapper, headers, upstream `main.cu/reference.h`, and frontend MLIR copied/generated for tracking; later needs paged-attention local-array projection support |
| `attentionMergeState` | `hecbench-master/attentionMergeState: merge_attn_states_kernel` | `attention_merge_f32`; `attention_merge_f16`; `attention_merge_bf16` | migrated, correct | FP32 repaired path plus scalarized half/bfloat16 paths active; runner compares `output/lse` |
| `attentionMultiHead` | `hecbench-master/attentionMultiHead: mha` | `mha_f32` | unsupported: cgeist CUB BlockReduce | CUDA wrapper and upstream `main.cu/reference.h` copied for tracking; cgeist crashes in PolygeistMem2Reg on CUB BlockReduce temporary forwarding before usable frontend MLIR is emitted |
| `convolution1D` | `hecbench-master/convolution1D: conv1d` | `conv1d_f32` | migrated, correct | basic FP32 path active at upstream largest size; tiled variants copied for tracking but not activated |
| `convolution3D` | `hecbench-master/convolution3D: conv3d_s1`, `conv3d_s2`, `conv3d_s3` | `conv3d_s1`, `conv3d_s2`, `conv3d_s3` | migrated, correct | basic FP32 s1/s2/s3 grid layouts active |
| `convolutionDeformable` | `hecbench-master/convolutionDeformable: modulated_deformable_im2col_gpu_kernel` | `im2col_f32` | blocked before lower | CUDA wrapper and helper sources copied for tracking, but frontend MLIR is missing; later needs affine.for iter_args lowering for bilinear sampling |
| `convolutionSeparable` | `hecbench-master/convolutionSeparable: conv_rows`, `conv_cols` | `conv_separable_f32` | migrated for TileLang, correct | upstream driver/reference sources copied; lower succeeds at upstream `8192x8192`; TileLang shared local memory printing is correct, Triton remains blocked on local `tt.make_ptr` |
| `dropout` | `hecbench-master/dropout: fused_dropout_kernel<VEC=1/2/4>` | `fused_vec1`; `fused_vec2`; `fused_vec4` | blocked before lower | CUDA wrappers copied/added for tracking; all three MLIR files generated with `-raise-scf-to-affine`; VEC2/VEC4 use an equivalent bool toggle spelling to avoid a Polygeist `arith.xori` type mismatch; later needs curand/std::pair state lowering |
| `dwconv` | `hecbench-master/dwconv: k3_rawptr`, `k3_packed` | `dwconv_k3_rawptr_f32`, `dwconv_k3_packed_f32` | migrated, correct | raw-pointer repaired k=3,m=1 path active; PackedTensorAccessor32 wrapper active with equivalent contiguous raw-pointer artifacts |
| `dwconv1d` | `hecbench-master/dwconv1d: kernel_forward` | `forward_f32` | blocked before lower | CUDA wrapper copied for tracking, but frontend MLIR is missing; later needs float4 byte-GEP load/store handling |
| `qkv_add_bias` | `hecbench-master/qkv: add_bias` | `qkv_add_bias_f32` | migrated, correct | only the standalone bias-add kernel from the cuBLAS path |
| `permute` | `hecbench-master/permute: permute_kernel` | `permute_qkv_f32` | migrated, correct | QKV permute kernel at the upstream fixed shape; upstream `main.cu` copied |
| `pool` | `hecbench-master/pool: KernelPool2DGrad` | `avgpool2d_grad_f32` | migrated, correct | upstream-size AvgPool2D grad path; local accumulator is promoted to loop-carried SSA |
| `quant3MatMul` | `hecbench-master/quant3MatMul: VecQuant3MatMulKernel` | `vecquant3_f32` | blocked before lower | CUDA wrapper, helper header, and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine`; later needs 3-bit unpack/dequantize accumulation lowering |
| `quantAQLM` | `hecbench-master/quantAQLM: Code1x16MatVec` | `code1x16_matvec` | unsupported: cgeist half2 warp path | CUDA wrapper and upstream `main.cu` copied for tracking; int4 codebook + half2 warp path crashes cgeist before usable frontend MLIR |
| `quantBnB` | `hecbench-master/quantBnB: kQuantize` | `kquantize` | unsupported: cgeist CUB helper-object path | CUDA wrapper, helper headers, and upstream `main.cu` copied for tracking; preserved BlockLoad/BlockStore helper-object lowering is outside the current migration scope |
| `tensorAccessor` | `hecbench-master/tensorAccessor: raw_accessor_kernel`, `tensor_packed_accessor_kernel` | `tensor_accessor_raw_f32`, `packed_accessor` | migrated, correct | raw pointer accessor and PackedTensorAccessor64 wrapper active; packed artifacts use equivalent contiguous raw indexing. Repeat=1 packed check: Triton 0.995x, TileLang 0.996x. |
| `glu` | `hecbench-master/glu: glu_kernel` | `glu_f32` | migrated, correct | one parameterized kernel; upstream `main.cu/reference.h` copied for split-dimension sweep tracking |
| `layout` | `hecbench-master/layout: AoSKernel, SoAKernel` | `layout_i32` | migrated, correct | AoS and SoA integer layout reductions at the upstream fixed shape; upstream `main.cu` copied for tracking |
| `layernorm` | `hecbench-master/layernorm: layernorm_forward_kernel0, layernorm_forward_kernel1, layernorm_forward_kernel2` | `forward0_f32`; `forward1_f32`; `forward2_f32` | forward0 migrated for TileLang; forward1/forward2 blocked in lower | upstream `main.cu/reference.h` copied for tracking; forward1/forward2 use cooperative-groups warp reductions that cgeist expands into helper-object struct state not currently supported by TileLift lower |
| `maxpool3d` | `hecbench-master/maxpool3d: maxpool3d` | `maxpool3d_f32` | migrated, correct | 2x2 max-pool at upstream full-size benchmark; upstream `main.cu` copied for tracking |
| `moe` | `hecbench-master/moe: moeSoftmax` | `softmax_tpb256` | unsupported: cgeist CUB BlockReduce | CUDA wrapper and kernel header copied for tracking; TopK stage copied too; CUB BlockReduce softmax crashes frontend mem2reg |
| `moe-align` | `hecbench-master/moe-align: count_and_sort_expert_tokens_kernel` | `count_sort` | blocked before lower | CUDA wrapper and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine`; later needs thread-stride loop bound and atomic handling |
| `moe-sum` | `hecbench-master/moe-sum: moe_sum_kernel<TOPK=2/3/4>`, `moe_sum_kernel_vec4<TOPK=2/3/4>` | `moe_sum_topk2_f32`, `moe_sum_topk3_f32`, `moe_sum_topk4_f32`, `sum_vec4_topk2`, `sum_vec4_topk3`, `sum_vec4_topk4` | migrated, correct | scalar TOPK=2/3/4 active on both backends; vec4 TOPK=2/3/4 migrated with scalarized contiguous 4-lane artifacts |
| `nonzero` | `hecbench-master/nonzero: write_indices` | `write_indices_i64` | migrated, correct | original TensorDims by-value wrapper active with equivalent scalar-dims artifacts |
| `concat` | `hecbench-master/concat: concat` | `concat_f32` | migrated, correct | one parameterized kernel; upstream `main.cu/reference.h` copied for `nhead`/split-size sweep tracking |
| `crossEntropy` | `hecbench-master/crossEntropy: loss_bwd` | `cross_entropy_loss_bwd_f32`; `cross_entropy_loss_bwd_f16` | migrated, correct | FP32 and half backward kernels active at upstream fixed shape; benchmark measurements recorded in `benchmark_results.json` |
| `dense-embedding` | `hecbench-master/dense-embedding: dense_esuhm2` | `dense_esuhm`; `dense_esuhm2`; `dense_esuhm3` | partially migrated | dense_esuhm/dense_esuhm2 remain blocked on thread-dependent loop bounds; flat dense_esuhm3 is correct with monotonic prefix-offset runner input |
| `f16atomic` | `hecbench-master/f16atomic: f16AtomicOnGlobalMem` | `f16_atomic_f16` | unsupported: cgeist half2 atomic | CUDA wrapper and upstream `main.cu` copied for tracking; half2 atomicAdd path does not produce usable frontend MLIR |
| `f16max` | `hecbench-master/f16max: hmax<half2>` | `hmax_half2` | unsupported: `__byte_perm` half2 lane selection | CUDA wrapper and upstream `main.cu` copied for tracking; upstream path depends on `__byte_perm` half2 lowering |
| `f16sp` | `hecbench-master/f16sp: scalarProductKernel_native_fp32` | `native_fp32` | unsupported: half2 shared reduction | CUDA wrapper, helper, and upstream `main.cu` copied for tracking; half2 input ABI plus shared `float2` reduction and atomic scalar-result handling are outside the current migration scope |
| `gemv` | `hecbench-master/gemv: gemv_quantized_int8` | `gemv_int8_quantized` | unsupported: cgeist vectorized reinterpret path | existing extracted wrapper plus upstream `main.cu/kernels.h/simple_tensor.h` copied for tracking; faithful migration needs upstream launch configs plus vectorized `__half4`/`int8_2` reinterpret lowering that does not produce usable frontend MLIR |
| `hadamard` | `hecbench-master/hadamard: fast_hadamard_transform_kernel` | `fast_hadamard_transform` | unsupported: cgeist helper/shuffle lowering | representative FP32 wrapper still hits cgeist frontend failures in helper array initialization and NVVM shuffle emission before usable frontend MLIR |
| `lut-gemm` | `hecbench-master/lut-gemm: _nqmv` | `nqmv64_fp16` | unsupported: cgeist half2 atomic | CUDA wrapper, required headers, and upstream driver/helper sources copied for tracking; half2 atomic accumulation path does not produce usable frontend MLIR |
| `vadd` | `hecbench-master/vadd: base_elementwise_add_kernel`, `vectorized_elementwise_add_kernel`, `tv_elementwise_add_kernel` | `binary_elementwise_f16_n` | migrated, correct | repaired base, manual fixed vectorized mapping, and manual fixed TV-layout mapping active; benchmark measurements recorded in `benchmark_results.json` |
| `gelu` | `hecbench-master/gelu: gelu_bias_loop_base`, `gelu_bias_loop` | `gelu_bias_f16` | migrated, correct | includes scalar repaired path and optimized half2 CUDA baseline comparison; upstream `main.cu/reference.h` copied for tracking |
| `geglu` | `hecbench-master/geglu: geglu_scalar_repaired_kernel / geglu_kernel` | `geglu_scalar_repaired_f32`, `geglu_vec` | migrated, correct | scalar repaired path correct on both backends; vectorized path uses a power-of-two 128-thread block shape and is correct on Triton/TileLang |
| `groupnorm` | `hecbench-master/groupnorm: groupnorm_forward_kernel` | `forward_f32_accum_repaired` | blocked in lower | repaired frontend MLIR copied at upstream size; upstream `common.h/main.cu/reference.h` copied; pointer null checks now lower, blocked on local struct `memref2pointer` + LLVM field GEP/stores |
| `f8cast` | `hecbench-master/f8cast: fp32_cvt_e4m3, fp32_cvt_e5m2` | `intrinsic_e4m3`, `intrinsic_e5m2` | migrated; E5M2 correct, E4M3 runtime-failed on current target | native FP8 intrinsic wrappers active; E4M3 artifact compiles to Triton source but current A800 target rejects fp8e4nv; TileLang FP8 compile is blocked by local cuda_fp8.h/e8m0 symbols |
| `quant_vllm` | `hecbench-master/quantVLLM: static_scaled_int8_quant_kernel`, `static_scaled_int8_azp_quant_kernel` | `quant_vllm_static_scaled_f32`, `quant_vllm_static_scaled_azp_f32` | migrated, correct | static scale with and without AZP active; upstream `main.cu/reference.h/utils.h` copied for dynamic variant tracking |
| `relu` | `hecbench-master/relu: Relu_impl1, Relu_impl2, ReluGrad_impl1, ReluGrad_impl2` | `relu_i8x4_i32`; `relu_grad_f16` | migrated, correct | int8-packed ReLU active; half ReluGrad impl1/impl2 active; benchmark measurements recorded in `benchmark_results.json` |
| `resnet-kernels` | `hecbench-master/resnet-kernels: kernel_512_one_128` | `kernel_512_one_128` | blocked before lower | CUDA wrapper and upstream kernel/util sources copied for tracking, but frontend MLIR is missing; later needs dynamic shared-memory tiled staging support |
| `reshapeKVCache` | `hecbench-master/reshapeKVCache: reshape_and_cache_kernel` | `reshape_f32_fp8` | migrated, correct | FP32 to FP8 cache reshape at upstream representative max point `num_tokens=1024`, `num_heads=32`, `head_size=128`, `block_size=32`, `x=8`; BF16 and other sweep points are not activated |
| `rotary` | `hecbench-master/rotary: unrolled_elementwise_kernel_for_multi_outputs` | `rotary_f32` | migrated, correct | original generic lambda/thrust tuple launcher active; generated artifacts use the equivalent contiguous two-output elementwise body. Repeat=1 check: Triton 1.000x, TileLang 1.004x. |
| `rmsnorm` | `hecbench-master/rmsnorm: rmsnorm_fwd_two_scan_kernel` | `rmsnorm_two_scan_f32` | migrated for TileLang, correct | copied with helper headers and upstream `main.cu/reference.h`; TileLang artifact generation and benchmark correctness pass; Triton remains blocked on local `tt.make_ptr` |
| `scan2` | `hecbench-master/scan2: ScanLargeArrays / prefixSum / blockAddition` | `scan_large_arrays_pipeline` | not_activated | source copied for tracking; timed path is a custom multi-kernel shared-memory scan pipeline |
| `scatter` | `hecbench-master/scatter: scatter_kernel` | `scatter_sum_f32` | migrated, correct | original TensorInfo by-value wrapper active; generated artifacts use equivalent contiguous raw-indexing. Repeat=1 check: Triton 0.994x, TileLang 1.001x. |
| `scatterAdd` | `hecbench-master/scatterAdd: scatterAdd2_kernel` | `scatter_add2_f32` | blocked before lower | CUDA wrapper and upstream `main.cu` copied for tracking, but frontend MLIR is missing; original blocker is dynamic shared-memory aliasing between float and int buffers |
| `softmax` | `hecbench-master/softmax: softMax` | `naive_f32` | migrated, correct | naive FP32 softmax active; optimized `softMax2` copied for tracking but not activated |
| `softmax-fused` | `hecbench-master/softmax-fused: scaled_masked_softmax_warp_forward` | `half_log2_7` | blocked in lower | copied at upstream recorded size with upstream `main.cu/reference.h`; blocked on vectorized half path represented as mismatched `llvm.getelementptr` element type |
| `softmax-online` | `hecbench-master/softmax-online: softmax_forward_online_kernel2` | `softmax_online2_f32` | blocked in lower | runtime `N/C` preserved at upstream `B*T=8192`, `V=50257`; kernel1/kernel3/baseline copied for tracking; blocked on thread-dependent `scf.for` normalization |
| `storeKVCache` | `hecbench-master/storeKVCache: store_kv_cache_256x1 / store_kv_cache_256x1_v4 / store_kv_cache_256x1_v2 / store_kv_cache_128x2` | `store_256x1`, `store_256x1_v4`, `store_256x1_v2`, `store_128x2` | migrated, correct | upstream scalar, aligned v4/v2, and 128x2 dispatch points active |
| `topk` | `hecbench-master/topk: radix_topk_one_block_kernel` | `topk_radix_f32` | unsupported: cgeist CUB radix path | CUDA wrapper and headers copied for tracking; preserved CUB radix workspace/helper path crashes before usable frontend MLIR is emitted |
| `unfold` | `hecbench-master/unfold: unfold_backward_elementwise_kernel` | `unfold_backward_i32` | migrated, correct | original 64x4 lambda-launch mapping active; metadata fixes `idx_dim = 0`, matching upstream `main.cu` |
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
| `attention` | `attention_kernel1`, `attention_kernel2`, `attention_kernel3`; fused block/warp/mixed reduce variants in `main.cu` | `attention_kernel1`, `attention_kernel2`, `attention_kernel3`; upstream `kernels.h/main.cu` copied for fused reduce tracking | Fused reduce variants not activated |
| `adam` | `adam` mode0 FP32 path | `adam_f32` at upstream `vector_size=10000`, `time_step=200`; upstream `main.cu/reference.h` copied for tracking | Fully migrated for the active FP32 path |
| `adamw` | fused 4-bit AdamW with packed int8 state, float2 parameter/gradient loads, per-block qscale updates, and CUB BlockReduce | `fused_4bit.cu`, `kernels.h`, and upstream `main.cu/reference.h` copied for tracking | Unsupported: cgeist/PolygeistMem2Reg crashes on the CUB BlockReduce temporary path before MLIR is emitted |
| `attention-paged` | `paged_attention_v1_kernel` FP32 HEAD_SIZE=32/BLOCK_SIZE=16 path | `paged_v1_f32_h32` and upstream `main.cu/reference.h` copied for tracking; MLIR generated without affine raising | Needs local-array projection support in logits/dot-product scratch path |
| `attentionMultiHead` | `mha` FP32 path with CUB BlockReduce max/sum and extern shared query/logit buffers | `mha_f32` and upstream `main.cu/reference.h` copied for tracking | Unsupported: cgeist crashes in PolygeistMem2Reg CUB BlockReduce temporary forwarding before usable frontend MLIR is emitted |
| `concat` | `concat` with upstream `nhead`/split-size sweep | `concat` for one run-bench size; upstream `main.cu/reference.h` copied for tracking | Additional upstream shape sweep sizes |
| `convolution1D` | basic `conv1d`; shared-memory `conv1d_tiled`; shared-memory caching `conv1d_tiled_caching`; FP64/FP32/INT16 and mask/block sweeps | basic FP32 `conv1d` active; upstream `main.cu` copied for tiled variant tracking | Tiled and tiled-caching variants not activated; FP64/INT16 and full mask/block sweep pending |
| `convolution3D` | `conv3d_s1`, `conv3d_s2`, and `conv3d_s3` | FP32 `conv3d_s1`, `conv3d_s2`, and `conv3d_s3` active | cuDNN library path excluded |
| `convolutionDeformable` | `modulated_deformable_im2col_gpu_kernel` | `im2col_f32` copied for tracking but no MLIR yet | Needs frontend artifact and then general affine.for iter_args lowering in deformable bilinear sampling |
| `convolutionSeparable` | `conv_rows`, `conv_cols` | copied and lowerable, upstream `main.cu/conv.cu/conv_gold.cu` copied for tracking; TileLang printable and correct at upstream size | Triton still needs local/shared memory promotion before printing |
| `dropout` | `fused_dropout_kernel` VEC1/VEC2/VEC4 variants | `fused_vec1`; `fused_vec2`; `fused_vec4` MLIR generated with `-raise-scf-to-affine`; upstream `main.cu` copied for tracking | Needs curand Philox/std::pair LLVM struct GEP handling; mask output comparison pending |
| `dwconv` | `k3_rawptr`; PackedTensorAccessor32 `k3_packed` | `k3_rawptr` and `k3_packed` active | None |
| `dwconv1d` | `kernel_forward` TimeX/RWKV forward path | `forward_f32` copied for tracking but no MLIR yet | Needs frontend artifact and then LLVM byte-GEP handling for float4 vectorized shared-memory load/store |
| `crossEntropy` | `loss_bwd` FP32 and half template specialization | `loss_bwd_f32`; `loss_bwd_f16`; upstream `main.cu`/`reference.h` copied for tracking | Half specialization active via standalone wrapper |
| `dense-embedding` | `dense_esuhm`, `dense_esuhm2`, `dense_esuhm3` | all three active; upstream `main.cu` copied for tracking | dense_esuhm/dense_esuhm2 need dynamic loop normalization; dense_esuhm3 runs with monotonic prefix-offset tensor generation |
| `f16atomic` | `f16AtomicOnGlobalMem` half2 atomic add | `f16_atomic_f16` and upstream `main.cu` copied for tracking | Unsupported: the half2 atomicAdd path does not produce usable frontend MLIR |
| `f16max` | `hmax<half2>` byte-permutation max path; scalar half variant in upstream main | `hmax_half2.cu` and upstream `main.cu` copied for tracking | Unsupported: `__byte_perm` half2 lane selection plus byte reinterpret-cast/GEP lowering; replacing it with ordinary max would change the benchmark |
| `f16sp` | `scalarProductKernel_intrinsics`, `scalarProductKernel_native_fp32`, `scalarProductKernel_native2_fp32` | `native_fp32.cu`, `kernels.h`, and upstream `main.cu` copied for tracking | Unsupported: half2 input ABI, shared `float2` reduction/local promotion, and atomic result comparison are outside the current migration scope |
| `f8cast` | `fp32_cvt_e4m3`, `fp32_cvt_e5m2` intrinsic paths | upstream `kernels.h/main.cu` copied for provenance tracking | E4M3 active but runtime-failed on current Triton target; E5M2 active and correct |
| `gemv` | `gemv_fp16`, `gemv_quantized_int8`, `gemv_quantized_int4`; upstream Makefile runs size 16384 with `512x2`, `128x8`, `32x32` blocks | existing `gemv_int8_quantized.cu` plus upstream `main.cu/kernels.h/simple_tensor.h` copied for tracking | Unsupported: faithful migration needs upstream launch-config preservation plus vectorized `__half4`/`int8_2` reinterpret lowering that does not produce usable frontend MLIR |
| `geglu` | `geglu_kernel` vectorized aligned load/store; scalar repaired surrogate | `geglu_scalar_repaired_kernel` and `geglu_kernel` active at `dim_last=5120`; `geglu_vec` uses `BLOCK_DIM_X=128` so Triton block shapes are power-of-two | None |
| `hadamard` | `fast_hadamard_transform_kernel` with launch-specialized chunks, shared-memory exchange, warp shuffles, float/half/bfloat16 variants | full source copied for tracking | Unsupported: representative FP32 wrapper still fails in cgeist before usable frontend MLIR |
| `gelu` | `gelu_bias_loop` vectorized half2; `gelu_bias_loop_base` scalar baseline | `gelu_bias_loop_base`, optimized half2 CUDA baseline comparison; upstream `main.cu/reference.h` copied for tracking | Direct vectorized half2 frontend IR still lowers through the repaired scalar-equivalent MLIR |
| `lut-gemm` | `_nqmv` and `_nqmv_bias` LUT-GEMM kernels with shared LUT, bitpacked weights, half math, and half2 atomic output accumulation | `nqmv64_fp16.cu` plus upstream driver/helper sources copied for tracking | Unsupported: half2 atomic accumulation does not produce usable frontend MLIR; scalarizing accumulation would change the benchmark |
| `glu` | `glu_kernel` over multiple split dimensions | `glu_kernel` for one run-bench shape; upstream `main.cu/reference.h` copied for tracking | Full upstream split-dimension sweep |
| `groupnorm` | Direct cgeist forward path and repaired accumulation MLIR | repaired MLIR plus upstream `common.h/main.cu/reference.h` copied but not lowerable yet | Direct cgeist path has wrong accumulation IR; repaired path is blocked on local struct `memref2pointer`; later needs multi-output comparison |
| `layernorm` | `layernorm_forward_kernel0`, `layernorm_forward_kernel1`, `layernorm_forward_kernel2` | `forward0_f32` MLIR generated with `-raise-scf-to-affine`; upstream `main.cu/reference.h` copied for forward1/forward2 tracking | TileLang correct for `forward0_f32`; Triton remains blocked on local `tt.make_ptr`; forward1/forward2 are current lower failures on cooperative-groups helper-object IR |
| `layout` | `AoSKernel`, `SoAKernel` | `aos`, `soa`; upstream `main.cu` copied for tracking | - |
| `maxpool3d` | `maxpool3d` | `maxpool3d`; upstream `main.cu` copied for tracking | - |
| `moe` | `moeSoftmax` followed by `moeTopK`; upstream runs `num_tokens=32768`, `num_experts=384`, `topK=1/2/4/8` | `softmax_tpb256.cu`, `kernels.h`, `main.cu`, and `reference.h` copied for softmax/topk tracking | Unsupported: softmax CUB BlockReduce crashes cgeist before usable frontend MLIR; TopK benchmark path depends on that softmax stage |
| `moe-align` | `count_and_sort_expert_tokens_kernel` | `count_sort` and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine` | Needs thread-stride loop bound support and atomic rank assignment handling |
| `moe-sum` | `moe_sum_kernel` TOPK 2/3/4 and vec4 variants | `sum_topk2`, `sum_topk3`, `sum_topk4`, `sum_vec4_topk2`, `sum_vec4_topk3`, and `sum_vec4_topk4` active; upstream `kernels.h/main.cu` copied for tracking | None |
| `nonzero` | `write_indices` with TensorDims by value | `write_indices_i64` active | None |
| `attentionMergeState` | `merge_attn_states_kernel` FP32/FP16/BF16 paths | `merge_f32`; manual fixed `merge_f16`; manual fixed `merge_bf16`; upstream `main.cu/reference.h` copied for tracking | None |
| `qkv` | `matmul_forward_kernel1`, cuBLAS path plus `add_bias`, `matmul_forward_kernel4`, cuBLASLt path | `add_bias` only; upstream `main.cu/common.h` copied into `qkv_add_bias` for tracking | Matmul kernels and library-backed paths |
| `permute` | `permute_kernel` for QKV layout transform | `permute_qkv`; upstream `main.cu` copied for tracking | - |
| `pool` | `KernelPool2DGrad` AvgPool NCHW path | `avgpool2d_grad_f32` active; upstream `main.cu/reference.h` copied for tracking | Runnable after local accumulator mem2reg and `scf.for` Triton printing; benchmark measurements recorded in `benchmark_results.json` |
| `quant3MatMul` | `VecQuant3MatMulKernel` base 3-bit quantized matmul | `vecquant3_f32`, `kernels.h`, and upstream `main.cu` copied for tracking; MLIR generated with `-raise-scf-to-affine` | Needs affine.for iter_args handling for unpack/dequantize accumulation |
| `quantAQLM` | `Code1x16MatVec` with int4 codebook lookup, shared int4 staging, half2 reinterpret casts, and warp shuffle reduction | `code1x16_matvec.cu` and upstream `main.cu` copied for tracking | Unsupported: the quantized half2 warp path crashes cgeist before usable frontend MLIR; scalar matvec rewrite would change the benchmark |
| `quantBnB` | `kQuantize` bitsandbytes-style quantization with BlockLoad/BlockStore helpers | `kquantize`, helper headers, and upstream `main.cu` copied for tracking but no MLIR yet | Unsupported: preserved BlockLoad/BlockStore helper-object subindex lowering is outside the current migration scope |
| `quantVLLM` | `static_scaled_int8_quant_kernel`, `static_scaled_int8_azp_quant_kernel`, `dynamic_scaled_int8_quant_kernel`, `dynamic_scaled_int8_azp_quant_kernel` | static scaled kernels with and without AZP active; upstream `main.cu/reference.h/utils.h` copied for dynamic variant tracking | Dynamic quantization kernels unsupported: cgeist CUB BlockReduce path fails before usable frontend MLIR is emitted |
| `relu` | `ReluGrad_impl1`, `ReluGrad_impl2`, `Relu_impl1`, `Relu_impl2` | `Relu_impl1`, `Relu_impl2`; manual fixed `ReluGrad_impl1`, `ReluGrad_impl2`; upstream `main.cu/reference.h` copied for tracking | - |
| `resnet-kernels` | `kernel_512_one_128`, other 128/256 one/winograd kernels | `kernel_512_one_128` and upstream 128/256/util sources copied for tracking but no MLIR yet | Needs frontend artifact and then shared-memory tiled staging/dominance repair |
| `reshapeKVCache` | `reshape_and_cache_kernel` over FP32/BF16, `block_size=16/32`, `x=1/2/4/8` at upstream `1024x32x128` | FP32 `reshape_f32_fp8` representative point at `block_size=32`, `x=8` | BF16 and remaining sweep points not activated |
| `rotary` | Generic multi-output elementwise launcher | `rotary_f32`; helper headers copied for provenance tracking | None |
| `rmsnorm` | `rmsnorm_fwd_two_scan_kernel` with reduce/load/store helpers | `two_scan_f32` active; upstream `main.cu/reference.h` copied for tracking | TileLang correct at upstream size; Triton remains blocked on local `tt.make_ptr` |
| `scan2` | `ScanLargeArrays`, `prefixSum`, and `blockAddition` custom scan kernels orchestrated by a host pipeline | full source copied for tracking | Not activated: needs runner metadata for the multi-kernel pipeline before individual kernels should be classified as TileLift failures |
| `scatter` | FP32 SUM scatter with TensorInfo by value | `scatter_sum_f32`; upstream `main.cu` copied for tracking | None |
| `scatterAdd` | `scatterAdd_kernel`, optimized `scatterAdd2_kernel` | `scatter_add2_f32` copied for tracking but no MLIR yet | Needs frontend artifact and then handling for dynamic shared-memory aliasing |
| `silu` | `silu_forward_kernel`, `silu_forward_kernel2`, `silu_backward_kernel`, `silu_backward_kernel2`, `silu_backward_kernel3` | `silu_forward_kernel`, `silu_forward_kernel2`, `silu_backward_kernel`, `silu_backward_kernel2`, `silu_backward_kernel3`; upstream `main.cu/common.h/reference.h` copied into split dirs | - |
| `softmax` | `softMax` naive per-slice kernel; optimized `softMax2` cooperative-groups warp kernel | `softMax` as `naive_f32`; upstream `main.cu` copied for optimized path tracking | Optimized `softMax2` not activated |
| `softmax-fused` | `scaled_masked_softmax_warp_forward` half specialization | `half_log2_7` plus upstream `main.cu/reference.h` copied but not lowerable yet | Needs typed/byte-view handling for vectorized half load/store path |
| `softmax-online` | `softmax_forward_online_kernel`, `softmax_forward_online_kernel2`, `softmax_forward_online_kernel3`, `softmax_forward_baseline_kernel` | `softmax_forward_online_kernel2`; upstream `main.cu` copied for kernel1/kernel3/baseline tracking | Needs general AffineBoundAnalysis-backed `scf.for` handling for lane-strided loops |
| `storeKVCache` | `store_kv_cache_256x1`, `store_kv_cache_256x1_v4`, `store_kv_cache_256x1_v2`, `store_kv_cache_128x2` | all four variants active; `kernels.h/main.cu` copied for provenance tracking | None |
| `tensorAccessor` | `raw_accessor_kernel`, `tensor_packed_accessor_kernel` | `raw_accessor_kernel`; `packed_accessor`; upstream `main.cu` copied for tracking | None |
| `topk` | `radix_topk_one_block_kernel` through `topk_radix` | `topk_radix_f32` copied for tracking but no MLIR yet | Unsupported: cgeist crashes before producing usable frontend MLIR for the preserved templated radix/CUB workspace path |
| `unfold` | `unfold_backward_elementwise_kernel` via lambda launcher | `backward_i32` active | None |
| `upsample` | `upsample_forward_kernel`, `upsample_forward_kernel2`, `upsample_backward_kernel`, `upsample_backward_kernel2` | `forward1`, `backward1`, `forward2`, `backward2`; upstream `main.cu` copied for vectorized variant tracking | None |
| `vadd` | `base_elementwise_add_kernel`, `vectorized_elementwise_add_kernel`, `tv_elementwise_add_kernel` | repaired `base_elementwise_add_kernel`; manual fixed vectorized launch mapping; manual fixed TV-layout launch mapping; upstream `main.cu` copied for variant tracking | None |
| `winograd` | `winograd_conv2d` F(2x2,3x3) path | `conv2d_f32` and upstream `main.cu` copied for tracking but no MLIR yet | Needs frontend artifact and local scalar-array/tile-array lowering |
| `word2vec` | `device_cbow` CBOW training kernel with negative sampling | `device_cbow.cu`, `cbow.cu`, `word2vec.cu` copied for tracking | Needs constant global, dynamic shared-memory, barrier, warp-reduction, and affine.for iter_args lowering |
| `LEETCUDA sgemm` | `sgemm_sliced_k_f32_kernel` from legacy LeetCUDA cases | `sliced_k_f32` | - |
| `LEETCUDA hgemm` | `hgemm_sliced_k_f16_kernel` from legacy LeetCUDA cases | `sliced_k_f16` | - |

## Full Backlog

| Master case | Active implementations | Unsupported / diagnosed implementations | bench status |
| --- | --- | --- | --- |
| `adam` | `adam_f32` / `adam` / `correct` | - | migrated as `adam_f32`; upstream `main.cu/reference.h` copied |
| `adamw` | - | `fused_4bit` / `fused_4bit_kernel` | unsupported: cgeist/PolygeistMem2Reg crashes on CUB BlockReduce temporary path with `replacement->val.getType() == elType` |
| `addBiasQKV` | - | `add_bias_qkv_fp8_bf16` / `FP8TrtAddQKVBiasKernel` | unsupported: upstream FP8 E4M3 + BF16 path needs frontend/cgeist support outside the current migration scope |
| `addBiasResidualLayerNorm` | - | `post_ln_v1_f32` / `addBiasResidualPostLayerNorm` | blocked: upstream `main.cu/reference.h` copied for tracking, lower currently stops on dynamic `affine.parallel` launch bounds before local-cache/warp-reduce lowering |
| `attention` | `kernel1_f32` / `attention_kernel1` / `correct`; `kernel2_f32` / `attention_kernel2` / `correct`; `kernel3_f32` / `attention_kernel3` / `correct` | `fused_block_reduce`; `fused_warp_reduce`; `fused_mixed_reduce` | standalone kernels migrated; fused reduce modes copied for tracking but not activated |
| `attention-paged` | - | `paged_v1_f32_h32` / `paged_attention_v1_kernel` | blocked: upstream `main.cu/reference.h` copied for tracking; MLIR generated without affine raising; paged-attention local-array projection pending |
| `attentionMergeState` | `merge_f32` / `merge_attn_states_kernel` / `correct`; `merge_f16` / `merge_attn_states_kernel<half>` / `correct`; `merge_bf16` / `merge_attn_states_kernel<__nv_bfloat16>` / `correct` | - | half/bfloat16 variants use manual fixed MLIR that preserves the upstream pack/thread mapping while scalarizing the 128-bit pack body |
| `attentionMultiHead` | - | `mha_f32` / `mha` | unsupported: cgeist/PolygeistMem2Reg crashes on CUB BlockReduce temporary forwarding with or without `-raise-scf-to-affine` |
| `concat` | `concat` / `concat` / `correct` | upstream shape sweep not fully covered | migrated as `concat` for one run-bench size; upstream `main.cu/reference.h` copied |
| `convolution1D` | `conv1d_f32` / `conv1d` / `correct` | `conv1d_tiled`; `conv1d_tiled_caching`; FP64/INT16 and full mask/block sweep | basic FP32 `conv1d` migrated; tiled variants copied for tracking but not activated |
| `convolution3D` | `conv3d_s1` / `conv3d_s1` / `correct`; `conv3d_s2` / `conv3d_s2` / `correct`; `conv3d_s3` / `conv3d_s3` / `correct` | - | basic FP32 s1/s2/s3 grid layouts migrated |
| `convolutionDeformable` | - | `im2col_f32` / `modulated_deformable_im2col_gpu_kernel` | blocked: copied for tracking, missing frontend MLIR; affine.for iter_args sampling path pending |
| `convolutionSeparable` | `conv-rows` / `conv_rows` / `correct`; `conv-cols` / `conv_cols` / `correct` | - | TileLang correct at upstream size via shared `T.alloc_shared`; Triton printer still fails on local `tt.make_ptr` |
| `crossEntropy` | `loss_bwd_f32` / `loss_bwd` / `correct` | `loss_bwd_f16` / `loss_bwd<__half, __half>` | FP32 and half migrated; half uses upstream input distribution and tolerance |
| `dense-embedding` | `dense_esuhm3` / `dense_esuhm3` / `correct`; `dense_esuhm2` / `dense_esuhm2` / blocked | `dense_esuhm` / `dense_esuhm` / blocked | dense_esuhm/dense_esuhm2 lower fail on thread-dependent loop bounds; flat dense_esuhm3 is active and correct |
| `dropout` | - | `fused_vec1`; `fused_vec2`; `fused_vec4` / `fused_dropout_kernel` | blocked: all three MLIR files generated with `-raise-scf-to-affine`; curand/std::pair lowering pending |
| `dwconv` | `k3_rawptr` / `conv_depthwise2d_forward_kernel` / `correct`; `k3_packed` / `conv_depthwise2d_forward_kernel` / `correct` | - | rawptr path and PackedTensorAccessor32 wrapper migrated |
| `dwconv1d` | - | `forward_f32` / `kernel_forward` | blocked: copied for tracking, missing frontend MLIR; float4 byte-GEP path pending |
| `f16atomic` | - | `f16_atomic_f16` / `f16AtomicOnGlobalMem` | unsupported: half2 atomicAdd path does not produce usable frontend MLIR through cgeist |
| `f16max` | - | `hmax_half2` / `hmax<half2>` | unsupported: `__byte_perm` half2 lane selection |
| `f16sp` | - | `scalarProductKernel_intrinsics`; `scalarProductKernel_native_fp32`; `scalarProductKernel_native2_fp32` | unsupported: half2 ABI, shared reduction, and atomic result handling are outside the current migration scope |
| `f8cast` | `intrinsic_e5m2` / `fp32_cvt_e5m2` / `correct`; `intrinsic_e4m3` / `fp32_cvt_e4m3` / `runtime_failed` | None | E5M2 intrinsic migrated on Triton; E4M3 generated but current Triton target rejects fp8e4nv; TileLang missing |
| `geglu` | `geglu_scalar_repaired` / `geglu_kernel` / `correct`; `geglu_vec` / `geglu_kernel` / `correct` | - | scalar repaired and vectorized paths migrated at recorded `dim_last=5120`; vector path uses a Triton-compatible 128-thread layout |
| `gelu` | `base_half_type_repaired` / `gelu_bias_loop_base` / `correct`; `optimized_half2` / `gelu_bias_loop` / `correct` | direct `base_half` frontend path; upstream `base_half_f32_compile.cu` | migrated as `gelu` scalar repaired plus optimized half2 comparison; upstream `main.cu/reference.h` copied |
| `gemv` | - | `gemv_int8_quantized` / `gemv_quantized_int8` | unsupported: upstream source copied for tracking; faithful path needs vectorized reinterpret lowering that crashes before usable frontend MLIR |
| `glu` | `glu` / `glu_kernel` / `correct` | upstream split-dimension sweep not fully covered | migrated as `glu` for one run-bench shape; upstream `main.cu/reference.h` copied |
| `groupnorm` | `forward_f32_accum_repaired` / `groupnorm_forward_kernel` / `correct` | `forward_f32`; `groupnorm_forward_kernel2`; `groupnorm_backward_kernel` | blocked: upstream `common.h/main.cu/reference.h` copied, lower fails on local struct `memref2pointer` + LLVM field GEP/stores |
| `hadamard` | - | `fast_hadamard_transform` / `fast_hadamard_transform_kernel` | unsupported: helper array initialization and NVVM shuffle emission fail before usable frontend MLIR |
| `layernorm` | `forward0_f32` / `layernorm_forward_kernel0` / `correct` | `forward1_f32` / `layernorm_forward_kernel1`; `forward2_f32` / `layernorm_forward_kernel2` | TileLang correct for `forward0_f32`; Triton remains blocked on local `tt.make_ptr`; forward1/forward2 are current lower failures on cooperative-groups helper-object IR |
| `layout` | `aos` / `AoSKernel` / `correct`; `soa` / `SoAKernel` / `correct` | - | migrated; upstream `main.cu` copied |
| `lut-gemm` | - | `nqmv64_fp16` / `_nqmv` | unsupported: half2 atomic accumulation path does not produce usable frontend MLIR through cgeist |
| `maxpool3d` | `maxpool3d` / `maxpool3d` / `correct` | - | migrated; upstream `main.cu` copied |
| `moe` | - | `softmax_tpb256` / `moeSoftmax`; `topk_tpb256` / `moeTopK` | unsupported: CUB BlockReduce softmax crashes cgeist frontend lowering; TopK benchmark path depends on that unsupported softmax stage |
| `moe-align` | - | `count_sort` / `count_and_sort_expert_tokens_kernel` | blocked: MLIR generated with `-raise-scf-to-affine`; thread-stride loop bound and atomic handling pending |
| `moe-sum` | `sum_topk2` / `moe_sum_kernel` / `correct`; `sum_topk3` / `moe_sum_kernel` / `correct`; `sum_topk4` / `moe_sum_kernel` / `correct`; `sum_vec4_topk2` / `moe_sum_kernel_vec4<TOPK=2>` / `correct`; `sum_vec4_topk3` / `moe_sum_kernel_vec4<TOPK=3>` / `correct`; `sum_vec4_topk4` / `moe_sum_kernel_vec4<TOPK=4>` / `correct` | - | scalar TOPK=3/4 keep the upstream reduction loop; vec4 variants preserve upstream CUDA source and use scalarized contiguous 4-lane artifacts |
| `nonzero` | `write_indices_i64` / `write_indices` / `correct` | - | original TensorDims wrapper migrated |
| `permute` | `permute_qkv` / `permute_kernel` / `correct` | - | migrated as `permute`; upstream `main.cu` copied |
| `pool` | `avgpool2d_grad_f32` / `KernelPool2DGrad` / `correct` | - | migrated; correct at upstream size, benchmark measurements recorded in `benchmark_results.json` |
| `qkv` | `add_bias` / `add_bias` / `correct` | `matmul_forward_kernel1`; `matmul_forward_kernel4`; cuBLAS/cuBLASLt paths | migrated as `qkv_add_bias` only; upstream `main.cu/common.h` copied for tracking |
| `quant3MatMul` | - | `vecquant3_f32` / `VecQuant3MatMulKernel` | blocked: MLIR generated with `-raise-scf-to-affine`; 3-bit unpack/dequantize iter_args pending |
| `quantAQLM` | - | `code1x16_matvec` / `Code1x16MatVec` | unsupported: cgeist crashes on quantized half2 codebook / warp shuffle path |
| `quantBnB` | - | `kquantize` / `kQuantize` | unsupported: preserved BlockLoad/BlockStore helper-object path is outside the current migration scope |
| `quantVLLM` | `static_scaled_f32` / `static_scaled_int8_quant_kernel` / `correct`; `static_scaled_azp` / `static_scaled_int8_azp_quant_kernel` / `correct` | `dynamic_scaled`; `dynamic_scaled_azp` | static scale with and without AZP migrated; dynamic variants unsupported due to cgeist CUB BlockReduce frontend failure |
| `relu` | `relu_i8x4` / `Relu_impl1` / `correct`; `relu_vmaxs4` / `Relu_impl2` / `correct`; `relu_grad_impl1` / `ReluGrad_impl1` / `correct`; `relu_grad_impl2` / `ReluGrad_impl2` / `correct` | - | half ReluGrad variants use manual fixed MLIR because the half2/float4 frontend path is scalarized for TileLift validation; impl2 is flattened to a 1D contiguous layout by layout assignment |
| `reshapeKVCache` | `reshape_f32_fp8` / `reshape_and_cache_kernel` / `correct` | BF16 and remaining `block_size`/`x` sweep points | FP32 representative point uses upstream `num_tokens=1024`, `num_heads=32`, `head_size=128`, `block_size=32`, `x=8` |
| `resnet-kernels` | - | `kernel_512_one_128` / `kernel_512_one_128` | blocked: upstream 128/256/util sources copied for tracking, missing frontend MLIR; shared-memory tiled staging pending |
| `rmsnorm` | `two_scan_f32` / `rmsnorm_fwd_two_scan_kernel` / `correct` | - | migrated for TileLang; benchmark correctness passes after the 1D reduce layout fix; Triton remains blocked on local `tt.make_ptr` |
| `rotary` | `rotary_f32` / `unrolled_elementwise_kernel_for_multi_outputs` / `correct` | None | original generic launcher migrated with equivalent contiguous two-output elementwise artifacts |
| `scan` | - | `scan_i32_128` / `scan<int, 128> / scan_bcao<int, 128>` | blocked: upstream `main.cu` copied for tracking, lower stops on shared-memory scan tree lowered through `scf.while`/barrier |
| `scan2` | - | `scan_large_arrays_pipeline` / `ScanLargeArrays, prefixSum, blockAddition` | not_activated: copied for tracking; custom multi-kernel shared-memory scan pipeline needs pipeline metadata before TileLift failure classification |
| `scatter` | `scatter_sum_f32` / `scatter_kernel` / `correct` | None | original TensorInfo by-value wrapper migrated with equivalent contiguous raw-indexing artifacts |
| `scatterAdd` | - | `scatter_add2_f32` / `scatterAdd2_kernel` | blocked: upstream `main.cu` copied for tracking, missing frontend MLIR; dynamic shared-memory aliasing pending |
| `silu` | `forward` / `silu_forward_kernel` / `correct`; `forward2` / `silu_forward_kernel2` / `correct`; `backward` / `silu_backward_kernel` / `correct`; `backward2` / `silu_backward_kernel2` / `correct`; `backward3` / `silu_backward_kernel3` / `correct` | - | migrated as `silu_forward` and `silu_backward`; upstream `main.cu/common.h/reference.h` copied into split dirs |
| `softmax` | `naive_f32` / `softMax` / `correct` | `optimized_softmax2` / `softMax2` | naive path migrated; optimized warp kernel copied for tracking but not activated |
| `softmax-fused` | - | `half_log2_7` / `scaled_masked_softmax_warp_forward` | blocked: upstream `main.cu/reference.h` copied, lower fails on mismatched `llvm.getelementptr` element type |
| `softmax-online` | `online2_f32` / `softmax_forward_online_kernel2` / `correct` | `online1_f32` / `softmax_forward_online_kernel`; `online3_f32` / `softmax_forward_online_kernel3`; `baseline_f32` / `softmax_forward_baseline_kernel` | blocked: variants copied for tracking, not lowerable yet |
| `storeKVCache` | `store_256x1` / `store_kv_cache_256x1` / `correct`; `store_256x1_v4` / `store_kv_cache_256x1_v4` / `correct`; `store_256x1_v2` / `store_kv_cache_256x1_v2` / `correct`; `store_128x2` / `store_kv_cache_128x2` / `correct` | - | migrated scalar 256x1, aligned v4/v2, and 128x2 paths |
| `tensorAccessor` | `raw` / `raw_accessor_kernel` / `correct`; `packed_accessor` / `tensor_packed_accessor_kernel` / `correct` | None | raw pointer and PackedTensorAccessor64 paths migrated |
| `tensorT` | `tensor_transpose` / `tensor_transpose` / `correct` | - | migrated with fixed upstream shape/stride metadata; TileLang repeat=1 correctness passes at upstream size, speedup 0.946x |
| `topk` | - | `topk_radix_f32` / `radix_topk_one_block_kernel` | unsupported: copied for tracking; preserved templated radix/CUB path crashes before usable frontend MLIR |
| `unfold` | `backward_i32` / `unfold_backward_elementwise_kernel` / `correct` | None | original 64x4 lambda-launch mapping migrated |
| `upsample` | `forward1` / `upsample_forward_kernel` / `correct`; `backward1` / `upsample_backward_kernel` / `correct`; `forward2` / `upsample_forward_kernel2` / `correct`; `backward2` / `upsample_backward_kernel2` / `correct` | None | scalar forward/backward migrated; vectorized forward2/backward2 use manual fixed MLIR with a fixed 16x16 launch |
| `vadd` | `base_f16_type_repaired` / `base_elementwise_add_kernel` / `correct`; `vectorized_elementwise_add` / `vectorized_elementwise_add_kernel` / `correct`; `tv_elementwise_add` / `tv_elementwise_add_kernel` / `correct` | None | base, vectorized, and TV-layout variants use manual fixed MLIR because cgeist half/half2 frontend output is not semantically usable; vectorized mapping is flattened to a 1D contiguous layout by layout assignment |
| `winograd` | - | `conv2d_f32` / `winograd_conv2d` | blocked: upstream `main.cu` copied for tracking, missing frontend MLIR; local tile-array lowering pending |
| `word2vec` | - | `device_cbow` / `device_cbow` | blocked: upstream training sources copied for tracking, constant exp table plus dynamic shared-memory CBOW training loop is not lowerable yet |
