#ifndef TILE_LIFT_TILE_OPS
#define TILE_LIFT_TILE_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tile_Dialect : Dialect {
  let name = "tt";
  let cppNamespace = "::tile_lift::tile";
  let hasConstantMaterializer = 1;
  let useDefaultTypePrinterParser = 1;
  let summary = "Tile intermediate representation";
  let description = [{
    Tile IR represents tile-level programs recovered from GPU SPMD input.
    It is intentionally a small semantic layer: control flow remains in standard
    MLIR dialects, while tile-level memory, collective and compute operations
    are represented here.
  }];
}

class Tile_Op<string mnemonic, list<Trait> traits = []>
    : Op<Tile_Dialect, mnemonic, traits>;

def Tile_PtrType : TypeDef<Tile_Dialect, "Pointer"> {
  let summary = "Tile pointer type";
  let description = [{
    Pointer type in Tile IR. Pointer types carry their scalar pointee type so
    tt.load/store can verify value types without depending on LLVM pointer
    lowering.
  }];

  let mnemonic = "ptr";
  let parameters = (ins "Type":$pointeeType);
  let assemblyFormat = "`<` $pointeeType `>`";
  let genVerifyDecl = 1;
}

class Tile_PtrOf<list<Type> pointeeTypes> :
    DialectType<Tile_Dialect,
                And<[CPred<"::llvm::isa<::tile_lift::tile::PointerType>($_self)">,
                     Concat<"[](::mlir::Type pointeeType) { return ",
                            SubstLeaves<"$_self", "pointeeType",
                                        AnyTypeOf<pointeeTypes>.predicate>,
                            "; }(::llvm::cast<::tile_lift::tile::PointerType>($_self).getPointeeType())">]>,
                "ptr", "::tile_lift::tile::PointerType">;

def Tile_Ptr : Tile_PtrOf<[AnyType]>;
def Tile_PtrTensor : RankedTensorOf<[Tile_Ptr]>;
def Tile_PtrLike : AnyTypeOf<[Tile_Ptr, Tile_PtrTensor]>;

def Tile_BoolTensor : RankedTensorOf<[I1]>;
def Tile_BoolLike : AnyTypeOf<[I1, Tile_BoolTensor]>;

def Tile_IntTensor : RankedTensorOf<[AnySignlessIntegerOrIndex]>;
def Tile_IntLike : AnyTypeOf<[AnySignlessIntegerOrIndex, Tile_IntTensor]>;

def Tile_Tensor : RankedTensorOf<[AnyType]>;
def Tile_Type : Type<CPred<"true">, "any type">;

def Tile_CacheModifierAttr : I32EnumAttr<
    "CacheModifier", "",
    [
      I32EnumAttrCase<"NONE", 1, "none">,
      I32EnumAttrCase<"CA", 2, "ca">,
      I32EnumAttrCase<"CG", 3, "cg">,
      I32EnumAttrCase<"WB", 4, "wb">,
      I32EnumAttrCase<"CS", 5, "cs">,
      I32EnumAttrCase<"WT", 6, "wt">,
      I32EnumAttrCase<"CV", 7, "cv">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

def Tile_EvictionPolicyAttr : I32EnumAttr<
    "EvictionPolicy", "",
    [
      I32EnumAttrCase<"NORMAL", 1, "evict_normal">,
      I32EnumAttrCase<"EVICT_FIRST", 2, "evict_first">,
      I32EnumAttrCase<"EVICT_LAST", 3, "evict_last">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

def Tile_AtomicRMWAttr : I32EnumAttr<
    "RMWOp", "",
    [
      I32EnumAttrCase<"AND", 1, "and">,
      I32EnumAttrCase<"OR", 2, "or">,
      I32EnumAttrCase<"XOR", 3, "xor">,
      I32EnumAttrCase<"ADD", 4, "add">,
      I32EnumAttrCase<"FADD", 5, "fadd">,
      I32EnumAttrCase<"MAX", 6, "max">,
      I32EnumAttrCase<"MIN", 7, "min">,
      I32EnumAttrCase<"UMAX", 8, "umax">,
      I32EnumAttrCase<"UMIN", 9, "umin">,
      I32EnumAttrCase<"XCHG", 10, "exch">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

def Tile_MemSemanticAttr : I32EnumAttr<
    "MemSemantic", "",
    [
      I32EnumAttrCase<"RELAXED", 1, "relaxed">,
      I32EnumAttrCase<"ACQUIRE", 2, "acquire">,
      I32EnumAttrCase<"RELEASE", 3, "release">,
      I32EnumAttrCase<"ACQUIRE_RELEASE", 4, "acq_rel">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

def Tile_MemSyncScopeAttr : I32EnumAttr<
    "MemSyncScope", "",
    [
      I32EnumAttrCase<"GPU", 1, "gpu">,
      I32EnumAttrCase<"CTA", 2, "cta">,
      I32EnumAttrCase<"SYSTEM", 3, "sys">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

def Tile_ProgramDimAttr : I32EnumAttr<
    "ProgramDim", "",
    [
      I32EnumAttrCase<"X", 0, "x">,
      I32EnumAttrCase<"Y", 1, "y">,
      I32EnumAttrCase<"Z", 2, "z">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

def Tile_InputPrecisionAttr : I32EnumAttr<
    "InputPrecision", "",
    [
      I32EnumAttrCase<"TF32", 0, "tf32">,
      I32EnumAttrCase<"TF32X3", 1, "tf32x3">,
      I32EnumAttrCase<"IEEE", 2, "ieee">,
      I32EnumAttrCase<"BF16X3", 3, "bf16x3">,
      I32EnumAttrCase<"BF16X6", 4, "bf16x6">
    ]> {
  let cppNamespace = "::tile_lift::tile";
}

//===----------------------------------------------------------------------===//
// Region ops
//===----------------------------------------------------------------------===//

def Tile_YieldOp : Tile_Op<"yield", [Pure, Terminator]> {
  let summary = "terminator for Tile regions";
  let arguments = (ins Variadic<AnyType>:$values);
  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, ::mlir::ValueRange{});
    }]>
  ];
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

def Tile_LaunchOp : Tile_Op<"launch", [
    AttrSizedOperandSegments,
    SingleBlockImplicitTerminator<"::tile_lift::tile::YieldOp">
  ]> {
  let summary = "tile-level kernel launch region";
  let arguments = (ins
    StrAttr:$kernel,
    Variadic<Index>:$grid,
    Variadic<Index>:$block
  );
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$kernel `grid` `(` $grid `)` `block` `(` $block `)` attr-dict-with-keyword $body `:` type($grid) `,` type($block)";
}

//===----------------------------------------------------------------------===//
// SPMD ids
//===----------------------------------------------------------------------===//

def Tile_GetProgramIdOp : Tile_Op<"get_program_id", [Pure]> {
  let summary = "get the current tile program id along an axis";
  let arguments = (ins Tile_ProgramDimAttr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "$axis attr-dict `:` type($result)";
}

def Tile_GetNumProgramsOp : Tile_Op<"get_num_programs", [Pure]> {
  let summary = "get the launch grid size along an axis";
  let arguments = (ins Tile_ProgramDimAttr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "$axis attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// Pointer and memory ops
//===----------------------------------------------------------------------===//

def Tile_MakeRangeOp : Tile_Op<"make_range", [Pure]> {
  let summary = "construct a one-dimensional lane range";
  let arguments = (ins
    I32Attr:$start,
    I32Attr:$end
  );
  let results = (outs AnyType:$result);
  let assemblyFormat = "$start `to` $end attr-dict `:` type($result)";
}

def Tile_MakePtrOp : Tile_Op<"make_ptr", [Pure]> {
  let summary = "bind a source memory object to a tile pointer";
  let arguments = (ins);
  let results = (outs Tile_Ptr:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Tile_AddPtrOp : Tile_Op<"addptr", [Pure]> {
  let summary = "construct tile pointers from a base and tile offsets";
  let arguments = (ins
    Tile_PtrLike:$ptr,
    Tile_IntLike:$offset
  );
  let results = (outs Tile_PtrLike:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$ptr `,` $offset attr-dict `:` type($ptr) `,` type($offset) `->` type($result)";
}

def Tile_LoadOp : Tile_Op<"load", [AttrSizedOperandSegments]> {
  let summary = "predicated tile-level memory load";
  let arguments = (ins
    Arg<Tile_PtrLike, "", [MemRead]>:$ptr,
    Optional<Tile_BoolLike>:$mask,
    Optional<Tile_Type>:$other,
    DefaultValuedAttr<Tile_CacheModifierAttr, "::tile_lift::tile::CacheModifier::NONE">:$cache,
    DefaultValuedAttr<Tile_EvictionPolicyAttr, "::tile_lift::tile::EvictionPolicy::NORMAL">:$evict,
    DefaultValuedAttr<BoolAttr, "false">:$is_volatile
  );
  let results = (outs Tile_Type:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$ptr (`mask` $mask^ `:` type($mask))? (`other` $other^ `:` type($other))? attr-dict `:` type($ptr) `->` type($result)";
}

def Tile_StoreOp : Tile_Op<"store"> {
  let summary = "predicated tile-level memory store";
  let arguments = (ins
    Arg<Tile_PtrLike, "", [MemWrite]>:$ptr,
    Tile_Type:$value,
    Optional<Tile_BoolLike>:$mask,
    DefaultValuedAttr<Tile_CacheModifierAttr, "::tile_lift::tile::CacheModifier::NONE">:$cache,
    DefaultValuedAttr<Tile_EvictionPolicyAttr, "::tile_lift::tile::EvictionPolicy::NORMAL">:$evict,
    UnitAttr:$ignore_cta
  );
  let hasVerifier = 1;
  let assemblyFormat = "$ptr `,` $value (`mask` $mask^ `:` type($mask))? attr-dict `:` type($ptr) `,` type($value)";
}

def Tile_AtomicRMWOp : Tile_Op<"atomic_rmw"> {
  let summary = "predicated tile-level atomic read-modify-write";
  let arguments = (ins
    Tile_AtomicRMWAttr:$atomic_rmw_op,
    Arg<Tile_PtrLike, "", [MemRead, MemWrite]>:$ptr,
    Tile_Type:$value,
    Optional<Tile_BoolLike>:$mask,
    Tile_MemSemanticAttr:$sem,
    Tile_MemSyncScopeAttr:$scope
  );
  let results = (outs Tile_Type:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$atomic_rmw_op $ptr `,` $value (`mask` $mask^ `:` type($mask))? `sem` `=` $sem `scope` `=` $scope attr-dict `:` type($ptr) `,` type($value) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Mask and shape ops
//===----------------------------------------------------------------------===//

def Tile_MaskOp : Tile_Op<"mask", [Pure]> {
  let summary = "tile-level lane mask";
  let arguments = (ins
    StrAttr:$predicate,
    Variadic<Tile_IntLike>:$inputs
  );
  let results = (outs AnyType:$result);
  let assemblyFormat = "$predicate `(` $inputs `)` attr-dict `:` functional-type($inputs, results)";
}

def Tile_SplatOp : Tile_Op<"splat", [Pure]> {
  let summary = "splat a scalar into a tile value";
  let arguments = (ins Tile_Type:$src);
  let results = (outs Tile_Tensor:$result);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

def Tile_ExpandDimsOp : Tile_Op<"expand_dims", [Pure]> {
  let summary = "insert a size-one tile dimension";
  let arguments = (ins Tile_Tensor:$src, I32Attr:$axis);
  let results = (outs Tile_Tensor:$result);
  let assemblyFormat = "$src `,` $axis attr-dict `:` type($src) `->` type($result)";
}

def Tile_BroadcastOp : Tile_Op<"broadcast", [Pure]> {
  let summary = "broadcast a tile value to a larger shape";
  let arguments = (ins Tile_Tensor:$src);
  let results = (outs Tile_Tensor:$result);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

def Tile_ReshapeOp : Tile_Op<"reshape", [Pure]> {
  let summary = "reinterpret a tile value with a different shape";
  let arguments = (ins
    Tile_Tensor:$src,
    UnitAttr:$allow_reorder,
    UnitAttr:$efficient_layout
  );
  let results = (outs Tile_Tensor:$result);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

def Tile_TransOp : Tile_Op<"trans", [Pure]> {
  let summary = "permute tile dimensions";
  let arguments = (ins Tile_Tensor:$src, DenseI32ArrayAttr:$order);
  let results = (outs Tile_Tensor:$result);
  let assemblyFormat = "$src $order attr-dict `:` type($src) `->` type($result)";
}

def Tile_ExtractOp : Tile_Op<"extract", [Pure]> {
  let summary = "extract a tile slice by fixing trailing dimensions";
  let arguments = (ins Tile_Tensor:$src, Variadic<Index>:$indices);
  let results = (outs Tile_Tensor:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$src `[` $indices `]` attr-dict `:` type($src) `->` type($result)";
}

def Tile_InsertOp : Tile_Op<"insert", [Pure]> {
  let summary = "insert a tile slice by fixing trailing dimensions";
  let arguments = (ins Tile_Tensor:$value, Tile_Tensor:$dest, Variadic<Index>:$indices);
  let results = (outs Tile_Tensor:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$value `into` $dest `[` $indices `]` attr-dict `:` type($value) `,` type($dest) `->` type($result)";
}

def Tile_JoinOp : Tile_Op<"join", [Pure]> {
  let summary = "join two tile values along a new minor dimension";
  let arguments = (ins Tile_Tensor:$lhs, Tile_Tensor:$rhs);
  let results = (outs Tile_Tensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
}

def Tile_SplitOp : Tile_Op<"split", [Pure]> {
  let summary = "split a tile value along its last dimension";
  let arguments = (ins Tile_Tensor:$src);
  let results = (outs Tile_Tensor:$out_lhs, Tile_Tensor:$out_rhs);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($out_lhs) `,` type($out_rhs)";
}

//===----------------------------------------------------------------------===//
// Compute and collective ops
//===----------------------------------------------------------------------===//

def Tile_CastOp : Tile_Op<"cast", [Pure]> {
  let summary = "elementwise tile value cast";
  let arguments = (ins Tile_Type:$src, StrAttr:$kind);
  let results = (outs Tile_Type:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$kind $src attr-dict `:` type($src) `->` type($result)";
}

def Tile_SelectOp : Tile_Op<"select", [Pure]> {
  let summary = "elementwise tile select";
  let arguments = (ins Tile_BoolLike:$cond, Tile_Type:$true_value, Tile_Type:$false_value);
  let results = (outs Tile_Type:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$cond `,` $true_value `,` $false_value attr-dict `:` type($cond) `,` type($true_value) `,` type($false_value) `->` type($result)";
}

def Tile_ReduceOp : Tile_Op<"reduce", [Pure]> {
  let summary = "tile-level reduction operation";
  let arguments = (ins
    Variadic<Tile_Tensor>:$srcs,
    I32Attr:$axis
  );
  let regions = (region SizedRegion<1>:$combiner);
  let results = (outs Variadic<Tile_Type>:$result);
  let assemblyFormat = "$srcs `axis` `=` $axis attr-dict-with-keyword $combiner `:` functional-type($srcs, results)";
}

def Tile_WarpReduceOp : Tile_Op<"warp.reduce", [Pure]> {
  let summary = "SPMD warp-level reduction operation";
  let arguments = (ins
    Variadic<Tile_Type>:$srcs,
    StrAttr:$mode
  );
  let regions = (region SizedRegion<1>:$combiner);
  let results = (outs Variadic<Tile_Type>:$results);
  let hasVerifier = 1;
  let assemblyFormat = "$srcs `mode` `=` $mode attr-dict-with-keyword $combiner `:` functional-type($srcs, results)";
}

def Tile_BlockReduceOp : Tile_Op<"block.reduce", [Pure]> {
  let summary = "SPMD block-level reduction operation";
  let arguments = (ins
    Variadic<Tile_Type>:$srcs,
    StrAttr:$mode
  );
  let regions = (region SizedRegion<1>:$combiner);
  let results = (outs Variadic<Tile_Type>:$results);
  let hasVerifier = 1;
  let assemblyFormat = "$srcs `mode` `=` $mode attr-dict-with-keyword $combiner `:` functional-type($srcs, results)";
}

def Tile_ReduceReturnOp : Tile_Op<"reduce.return", [
    Pure,
    Terminator
  ]> {
  let summary = "terminator for tt.reduce combiner";
  let arguments = (ins Variadic<AnyType>:$result);
  let assemblyFormat = "attr-dict ($result^ `:` type($result))?";
}

def Tile_ScanOp : Tile_Op<"scan", [Pure]> {
  let summary = "tile-level associative scan";
  let arguments = (ins
    Variadic<Tile_Tensor>:$srcs,
    I32Attr:$axis,
    BoolAttr:$reverse
  );
  let regions = (region SizedRegion<1>:$combiner);
  let results = (outs Variadic<Tile_Tensor>:$result);
  let assemblyFormat = "$srcs `axis` `=` $axis `reverse` `=` $reverse attr-dict-with-keyword $combiner `:` functional-type($srcs, results)";
}

def Tile_ScanReturnOp : Tile_Op<"scan.return", [
    HasParent<"ScanOp">,
    Pure,
    Terminator
  ]> {
  let summary = "terminator for tt.scan combiner";
  let arguments = (ins Variadic<AnyType>:$result);
  let assemblyFormat = "attr-dict ($result^ `:` type($result))?";
}

def Tile_DotOp : Tile_Op<"dot", [Pure]> {
  let summary = "tile-level dot/matmul operation";
  let arguments = (ins
    Tile_Tensor:$a,
    Tile_Tensor:$b,
    Tile_Tensor:$c,
    DefaultValuedAttr<Tile_InputPrecisionAttr, "::tile_lift::tile::InputPrecision::IEEE">:$input_precision,
    DefaultValuedAttr<I32Attr, "0">:$max_num_imprecise_acc
  );
  let results = (outs Tile_Tensor:$d);
  let assemblyFormat = "$a `,` $b `,` $c attr-dict `:` type($a) `,` type($b) `,` type($c) `->` type($d)";
}

#endif // TILE_LIFT_TILE_OPS
