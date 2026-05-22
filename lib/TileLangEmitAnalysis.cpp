#include "TileLift/TileLangEmitAnalysis.h"
#include "TileLift/TileLangPrintUtils.h"

#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>

using namespace mlir;

namespace tile_lift {

using tilelang::tileLangType;

SmallVector<int64_t, 4> TileLangEmitAnalysis::shape(Type Ty) const {
  SmallVector<int64_t, 4> Result;
  if (auto Shaped = dyn_cast<ShapedType>(Ty))
    llvm::append_range(Result, Shaped.getShape());
  return Result;
}

std::optional<int64_t>
TileLangEmitAnalysis::staticFlatShape(DenseI64ArrayAttr Shape) const {
  if (!Shape)
    return std::nullopt;
  int64_t Size = 1;
  for (int64_t Dim : Shape.asArrayRef()) {
    if (ShapedType::isDynamic(Dim) || Dim <= 0)
      return std::nullopt;
    Size *= Dim;
  }
  return Size;
}

bool TileLangEmitAnalysis::isBoolLike(Type Ty) const {
  if (auto Shaped = dyn_cast<ShapedType>(Ty))
    Ty = Shaped.getElementType();
  return Ty.isInteger(1);
}

TileLangStoragePlan
TileLangEmitAnalysis::analyzeStorage(tile::MakePtrOp Op) const {
  TileLangStoragePlan Plan;
  if (Op->hasAttr("tile.source_arg")) {
    Plan.Kind = TileLangStorageKind::GlobalArgument;
    return Plan;
  }

  if (!Op->hasAttr("tile.alloca")) {
    Plan.Diagnostic = "tt.make_ptr has neither tile.source_arg nor tile.alloca";
    return Plan;
  }

  auto PtrTy = dyn_cast<tile::PointerType>(Op.getResult().getType());
  std::optional<int64_t> FlatSize =
      staticFlatShape(Op->getAttrOfType<DenseI64ArrayAttr>("tile.alloc_shape"));
  if (!PtrTy || !FlatSize) {
    Plan.Diagnostic = "local tt.make_ptr requires scalar pointee and static "
                      "tile.alloc_shape";
    return Plan;
  }

  ArrayRef<int64_t> LogicalShape =
      Op->getAttrOfType<DenseI64ArrayAttr>("tile.alloc_shape").asArrayRef();
  Plan.Kind = LogicalShape.empty() ? TileLangStorageKind::LocalScalar
                                   : TileLangStorageKind::SharedAllocation;
  Plan.FlatSize = FlatSize;
  return Plan;
}

TileLangBinaryExprPlan
TileLangEmitAnalysis::analyzeXor(arith::XOrIOp Op) const {
  TileLangBinaryExprPlan Plan;
  Plan.Operator = isBoolLike(Op.getResult().getType()) ? "!=" : "^";
  return Plan;
}

TileLangBinaryCallPlan
TileLangEmitAnalysis::analyzeSignedDiv(arith::DivSIOp Op) const {
  TileLangBinaryCallPlan Plan;
  Plan.Callee = "T.truncdiv";
  return Plan;
}

TileLangBinaryCallPlan
TileLangEmitAnalysis::analyzeSignedRem(arith::RemSIOp Op) const {
  TileLangBinaryCallPlan Plan;
  Plan.Callee = "T.truncmod";
  return Plan;
}

TileLangDotPlan TileLangEmitAnalysis::analyzeDot(tile::DotOp Op) const {
  TileLangDotPlan Plan;
  Plan.AShape = shape(Op.getA().getType());
  Plan.BShape = shape(Op.getB().getType());
  Plan.CShape = shape(Op.getC().getType());
  Plan.ResultShape = shape(Op.getResult().getType());
  unsigned Rank = Plan.ResultShape.size();
  if (Rank < 2) {
    Plan.Diagnostic = "TileLang printer requires tt.dot rank >= 2";
    return Plan;
  }
  if (Plan.AShape.size() != Rank || Plan.BShape.size() != Rank ||
      Plan.CShape.size() != Rank) {
    Plan.Diagnostic = "TileLang printer requires tt.dot operands to have "
                      "the same rank as the result";
    return Plan;
  }

  Plan.M = Plan.ResultShape[Rank - 2];
  Plan.N = Plan.ResultShape[Rank - 1];
  Plan.K = Plan.AShape[Rank - 1];
  if (Plan.AShape[Rank - 2] != Plan.M ||
      Plan.BShape[Rank - 2] != Plan.K ||
      Plan.BShape[Rank - 1] != Plan.N || Plan.CShape != Plan.ResultShape) {
    Plan.Diagnostic = "TileLang printer only supports batched tt.dot with "
                      "A[..., M, K], B[..., K, N], C[..., M, N]";
    return Plan;
  }

  for (unsigned I = 0; I + 2 < Rank; ++I) {
    if (Plan.AShape[I] != Plan.ResultShape[I] ||
        Plan.BShape[I] != Plan.ResultShape[I]) {
      Plan.Diagnostic = "TileLang printer requires matching tt.dot batch "
                        "dimensions";
      return Plan;
    }
    Plan.BatchShape.push_back(Plan.ResultShape[I]);
  }

  for (int64_t Dim : Plan.ResultShape) {
    if (ShapedType::isDynamic(Dim) || Dim <= 0) {
      Plan.Diagnostic =
          "TileLang printer requires static positive tt.dot shapes";
      return Plan;
    }
  }

  for (int64_t Dim : Plan.BatchShape)
    Plan.BatchSize *= Dim;

  Plan.Supported = true;
  return Plan;
}

TileLangCopyRegionPlan TileLangEmitAnalysis::analyzeFlatCopyRegion(
    StringRef Base, StringRef FlatLength, Type ElementType,
    ArrayRef<int64_t> TileShape, StringRef BaseOffset,
    ArrayRef<std::string> Strides) const {
  TileLangCopyRegionPlan Plan;
  if (TileShape.size() == 1 && Strides.size() == 1 && Strides[0] == "1") {
    std::string Extent = std::to_string(TileShape[0]);
    Plan.Region = Base.str() + "[" + BaseOffset.str() + ":" +
                  BaseOffset.str() + " + " + Extent + "]";
    Plan.Supported = true;
    return Plan;
  }

  if (TileShape.size() != 2 || Strides.size() != 2 || Strides[1] != "1") {
    Plan.Diagnostic = "unsupported flat TileLang copy region";
    return Plan;
  }

  if (FlatLength.empty()) {
    Plan.Diagnostic = "flat copy region needs a static 1D base length";
    return Plan;
  }

  std::string Major = Strides[0];
  std::string Row = "((" + BaseOffset.str() + ") // " + Major + ")";
  std::string Col = "((" + BaseOffset.str() + ") % " + Major + ")";
  std::string ViewShape =
      "(T.ceildiv(" + FlatLength.str() + ", " + Major + "), " + Major + ")";
  std::string View = "T.Tensor(" + ViewShape + ", " +
                     tileLangType(ElementType) + ", " + Base.str() + ".data)";
  Plan.Region =
      View + "[" + Row + ":" + Row + " + " + std::to_string(TileShape[0]) +
      ", " + Col + ":" + Col + " + " + std::to_string(TileShape[1]) + "]";
  Plan.Supported = true;
  return Plan;
}

TileLangReduceLayoutPlan TileLangEmitAnalysis::analyzeReduceLayout(
    Value Src, StringRef SrcName, Type SrcType, Value Dst, StringRef DstName,
    ArrayRef<int64_t> DstShape, unsigned Axis, int64_t Threads) const {
  TileLangReduceLayoutPlan Plan;
  SmallVector<int64_t, 4> SrcShape = shape(SrcType);
  if (SrcShape.empty() || Axis >= SrcShape.size()) {
    Plan.Diagnostic = "reduce source rank is empty or axis is out of range";
    return Plan;
  }

  int64_t ReduceExtent = SrcShape[Axis];
  if (ReduceExtent == ShapedType::kDynamic || ReduceExtent < 4 ||
      ReduceExtent % 4 != 0) {
    Plan.Diagnostic = "TileLang reduce layout currently requires a static "
                      "reduce extent divisible by 4";
    return Plan;
  }

  if (SrcShape.size() == 1 && Axis == 0 && DstShape.size() == 1 &&
      DstShape[0] == 1) {
    int64_t ActiveThreads = std::min<int64_t>(Threads, SrcShape[0]);
    if (ActiveThreads <= 0)
      ActiveThreads = SrcShape[0];
    Plan.Entries.push_back(
        {Src,
         "reduce1_src_" + std::to_string(SrcShape[0]),
         SrcName.str() + ": TL.Fragment([" + std::to_string(SrcShape[0]) +
             "], forward_fn=lambda q: (q % " +
             std::to_string(ActiveThreads) + ", q // " +
             std::to_string(ActiveThreads) + "))"});
    Plan.Entries.push_back(
        {Dst, "reduce1_dst",
         DstName.str() +
             ": TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), "
             "replicate=" +
             std::to_string(ActiveThreads) + ")"});
    Plan.Supported = true;
    return Plan;
  }

  if (SrcShape.size() == 2 && Axis == 1 && DstShape.size() == 1 &&
      DstShape[0] == SrcShape[0]) {
    int64_t Lanes = 1;
    if (SrcShape[0] > 0 && Threads >= SrcShape[0])
      Lanes = std::min<int64_t>(4, std::max<int64_t>(1, Threads / SrcShape[0]));
    while (Lanes > 1 && SrcShape[1] % Lanes != 0)
      --Lanes;
    std::string Lane = std::to_string(Lanes);
    Plan.Entries.push_back(
        {Src,
         "reduce2_src_" + std::to_string(SrcShape[0]) + "x" +
             std::to_string(SrcShape[1]),
         SrcName.str() + ": TL.Fragment([" + std::to_string(SrcShape[0]) +
             ", " + std::to_string(SrcShape[1]) +
             "], forward_fn=lambda p, q: (p * " + Lane + " + q % " +
             Lane + ", q // " + Lane + "))"});
    std::string DstLayout =
        DstName.str() + ": TL.Fragment([" + std::to_string(DstShape[0]);
    if (Lanes == 1) {
      DstLayout += "], forward_fn=lambda p: (p, 0))";
    } else {
      DstLayout += "], forward_fn=lambda p, rep: (p * " + Lane +
                   " + rep, 0), replicate=" + Lane + ")";
    }
    Plan.Entries.push_back(
        {Dst, "reduce2_dst_" + std::to_string(DstShape[0]), DstLayout});
    Plan.Supported = true;
    return Plan;
  }

  if (SrcShape.size() == 3 && Axis == 2 && DstShape.size() == 2 &&
      DstShape[0] == SrcShape[0] && DstShape[1] == SrcShape[1]) {
    int64_t OuterExtent = SrcShape[0] * SrcShape[1];
    if (OuterExtent > Threads) {
      std::string Thread = std::to_string(Threads);
      std::string LocalBase =
          "(p // " + Thread + ") * " + std::to_string(SrcShape[1]);
      Plan.Entries.push_back(
          {Src,
           "reduce3_axis2_src_" + std::to_string(SrcShape[0]) + "x" +
               std::to_string(SrcShape[1]) + "x" +
               std::to_string(SrcShape[2]),
           SrcName.str() + ": TL.Fragment([" + std::to_string(SrcShape[0]) +
               ", " + std::to_string(SrcShape[1]) + ", " +
               std::to_string(SrcShape[2]) +
               "], forward_fn=lambda p, q, r: (p % " + Thread + ", (" +
               LocalBase + " + q) * " + std::to_string(SrcShape[2]) +
               " + r))"});
      Plan.Entries.push_back(
          {Dst,
           "reduce3_axis2_dst_" + std::to_string(SrcShape[0]) + "x" +
               std::to_string(SrcShape[1]),
           DstName.str() + ": TL.Fragment([" +
               std::to_string(DstShape[0]) + ", " +
               std::to_string(DstShape[1]) +
               "], forward_fn=lambda p, q: (p % " + Thread + ", " +
               LocalBase + " + q))"});
      Plan.Supported = true;
      return Plan;
    }

    int64_t Lanes = 1;
    if (OuterExtent > 0 && Threads >= OuterExtent)
      Lanes = std::min<int64_t>(4, std::max<int64_t>(1, Threads / OuterExtent));
    while (Lanes > 1 && SrcShape[2] % Lanes != 0)
      --Lanes;
    std::string Outer = "(" + std::to_string(SrcShape[1]) + " * p + q)";
    std::string Lane = std::to_string(Lanes);
    Plan.Entries.push_back(
        {Src,
         "reduce3_axis2_src_" + std::to_string(SrcShape[0]) + "x" +
             std::to_string(SrcShape[1]) + "x" +
             std::to_string(SrcShape[2]),
         SrcName.str() + ": TL.Fragment([" + std::to_string(SrcShape[0]) +
             ", " + std::to_string(SrcShape[1]) + ", " +
             std::to_string(SrcShape[2]) +
             "], forward_fn=lambda p, q, r: (" + Outer + " * " + Lane +
             " + r % " + Lane + ", r // " + Lane + "))"});
    std::string DstLayout =
        DstName.str() + ": TL.Fragment([" + std::to_string(DstShape[0]) +
        ", " + std::to_string(DstShape[1]);
    if (Lanes == 1) {
      DstLayout += "], forward_fn=lambda p, q: (" + Outer + ", 0))";
    } else {
      DstLayout += "], forward_fn=lambda p, q, rep: (" + Outer + " * " +
                   Lane + " + rep, 0), replicate=" + Lane + ")";
    }
    Plan.Entries.push_back(
        {Dst,
         "reduce3_axis2_dst_" + std::to_string(DstShape[0]) + "x" +
             std::to_string(DstShape[1]),
         DstLayout});
    Plan.Supported = true;
    return Plan;
  }

  if (SrcShape.size() == 2 && Axis == 0 && DstShape.size() == 1 &&
      DstShape[0] == SrcShape[1]) {
    int64_t Lanes = 1;
    if (SrcShape[1] > 0 && Threads >= SrcShape[1])
      Lanes = std::min<int64_t>(4, std::max<int64_t>(1, Threads / SrcShape[1]));
    while (Lanes > 1 && SrcShape[0] % Lanes != 0)
      --Lanes;
    std::string Lane = std::to_string(Lanes);
    Plan.Entries.push_back(
        {Src,
         "reduce2_axis0_src_" + std::to_string(SrcShape[0]) + "x" +
             std::to_string(SrcShape[1]),
         SrcName.str() + ": TL.Fragment([" + std::to_string(SrcShape[0]) +
             ", " + std::to_string(SrcShape[1]) +
             "], forward_fn=lambda p, q: (q * " + Lane + " + p % " +
             Lane + ", p // " + Lane + "))"});
    std::string DstLayout =
        DstName.str() + ": TL.Fragment([" + std::to_string(DstShape[0]);
    if (Lanes == 1) {
      DstLayout += "], forward_fn=lambda q: (q, 0))";
    } else {
      DstLayout += "], forward_fn=lambda q, rep: (q * " + Lane +
                   " + rep, 0), replicate=" + Lane + ")";
    }
    Plan.Entries.push_back(
        {Dst, "reduce2_axis0_dst_" + std::to_string(DstShape[0]), DstLayout});
    Plan.Supported = true;
    return Plan;
  }

  Plan.Diagnostic = "unsupported TileLang reduce layout shape";
  return Plan;
}

} // namespace tile_lift
