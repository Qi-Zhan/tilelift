#include "TileLift/Passes.h"

#include "TileLift/AccessAnalysis.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <memory>
#include <optional>

using namespace mlir;

namespace tile_lift {
namespace {

enum class CombineKind {
  AddI,
  AddF,
  MulI,
  MulF,
  MaximumF,
  MinimumF,
  MaxSI,
  MinSI,
};

struct PointerImage {
  Value Base;
  TileExprImage Offset;
};

struct ReductionMatch {
  Value LoopIV;
  Value AccArg;
  Value Init;
  Value Input;
  Value Yielded;
  int64_t LowerBound;
  int64_t UpperBound;
  RankedTensorType ReduceTy;
  CombineKind Kind;
  Operation *Combiner = nullptr;
  tile::LoadOp Load;
  SmallVector<Value, 4> InsertIndices;
  bool InitIsIdentity = false;
  bool UseGenericExpansion = false;
};

struct SharedTreeReductionMatch {
  tile::StoreOp InitStore;
  tile::StoreOp StrideInitStore;
  tile::LoadOp FinalLoad;
  Value Input;
  CombineKind Kind;
};

static bool sameShape(ArrayRef<int64_t> A, ArrayRef<int64_t> B) {
  return A.size() == B.size() && llvm::equal(A, B);
}

static Value stripIndexCasts(Value V) {
  while (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
    V = Cast.getIn();
  return V;
}

static bool sameIgnoringIndexCasts(Value Lhs, Value Rhs) {
  return stripIndexCasts(Lhs) == stripIndexCasts(Rhs);
}

static Value stripSplatAndIndexCasts(Value V) {
  while (V) {
    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>()) {
      V = Cast.getIn();
      continue;
    }
    if (auto Splat = V.getDefiningOp<tile::SplatOp>()) {
      V = Splat.getSrc();
      continue;
    }
    return V;
  }
  return {};
}

static void appendUniqueSymbols(SmallVectorImpl<Value> &Symbols,
                                ArrayRef<Value> NewSymbols) {
  for (Value Symbol : NewSymbols) {
    if (!llvm::is_contained(Symbols, Symbol))
      Symbols.push_back(Symbol);
  }
}

static AffineExpr remapSymbols(AffineExpr Expr, ArrayRef<Value> OldSymbols,
                               ArrayRef<Value> NewSymbols) {
  SmallVector<AffineExpr, 4> Replacements;
  Replacements.reserve(OldSymbols.size());
  MLIRContext *Context = Expr.getContext();
  for (Value Symbol : OldSymbols) {
    auto It = llvm::find(NewSymbols, Symbol);
    Replacements.push_back(
        getAffineSymbolExpr(std::distance(NewSymbols.begin(), It), Context));
  }
  return Expr.replaceSymbols(Replacements);
}

static FailureOr<TileExprImage> mergeAdd(TileExprImage Lhs, TileExprImage Rhs) {
  SmallVector<int64_t, 4> Shape;
  if (Lhs.Shape.empty()) {
    Shape = Rhs.Shape;
  } else if (Rhs.Shape.empty()) {
    Shape = Lhs.Shape;
  } else if (sameShape(Lhs.Shape, Rhs.Shape)) {
    Shape = Lhs.Shape;
  } else {
    return failure();
  }

  SmallVector<Value, 4> Symbols;
  appendUniqueSymbols(Symbols, Lhs.Symbols);
  appendUniqueSymbols(Symbols, Rhs.Symbols);
  AffineExpr Expr = remapSymbols(Lhs.Expr, Lhs.Symbols, Symbols) +
                    remapSymbols(Rhs.Expr, Rhs.Symbols, Symbols);
  Expr = simplifyAffineExpr(Expr, Shape.size(), Symbols.size());
  return TileExprImage{Expr, std::move(Shape), std::move(Symbols)};
}

static SmallVector<int64_t, 4> rankedShape(Type Ty) {
  SmallVector<int64_t, 4> Shape;
  if (auto Tensor = dyn_cast<RankedTensorType>(Ty))
    llvm::append_range(Shape, Tensor.getShape());
  return Shape;
}

static FailureOr<SmallVector<int64_t, 4>> mergeShapes(ArrayRef<int64_t> A,
                                                      ArrayRef<int64_t> B) {
  if (A.empty())
    return SmallVector<int64_t, 4>(B);
  if (B.empty())
    return SmallVector<int64_t, 4>(A);
  if (!sameShape(A, B))
    return failure();
  return SmallVector<int64_t, 4>(A);
}

static FailureOr<int64_t> constantAffineExpr(AffineExpr Expr) {
  auto Constant = Expr.dyn_cast<AffineConstantExpr>();
  if (!Constant)
    return failure();
  return Constant.getValue();
}

static std::optional<int64_t> constantInteger(Value V) {
  auto Constant = V.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Attr)
    return std::nullopt;
  return Attr.getInt();
}

static std::optional<int64_t> constantIndexOrInteger(Value V);

enum class ReductionExprKind { Add, Sub, Mul, FloorDiv, Mod };

static FailureOr<TileExprImage> parseReductionTileExpr(Value Input);

static FailureOr<TileExprImage>
parseReductionBinaryExpr(Value Input, ReductionExprKind Kind) {
  Operation *Op = Input.getDefiningOp();
  if (!Op || Op->getNumOperands() != 2)
    return failure();

  FailureOr<TileExprImage> Lhs =
      parseReductionTileExpr(Op->getOperand(0));
  FailureOr<TileExprImage> Rhs =
      parseReductionTileExpr(Op->getOperand(1));
  if (failed(Lhs) || failed(Rhs))
    return failure();

  FailureOr<SmallVector<int64_t, 4>> Shape =
      mergeShapes(Lhs->Shape, Rhs->Shape);
  if (failed(Shape))
    return failure();

  SmallVector<Value, 4> Symbols;
  appendUniqueSymbols(Symbols, Lhs->Symbols);
  appendUniqueSymbols(Symbols, Rhs->Symbols);
  AffineExpr LhsExpr = remapSymbols(Lhs->Expr, Lhs->Symbols, Symbols);
  AffineExpr RhsExpr = remapSymbols(Rhs->Expr, Rhs->Symbols, Symbols);

  AffineExpr Expr;
  switch (Kind) {
  case ReductionExprKind::Add:
    Expr = LhsExpr + RhsExpr;
    break;
  case ReductionExprKind::Sub:
    Expr = LhsExpr - RhsExpr;
    break;
  case ReductionExprKind::Mul: {
    FailureOr<int64_t> LhsConstant = constantAffineExpr(LhsExpr);
    FailureOr<int64_t> RhsConstant = constantAffineExpr(RhsExpr);
    if (succeeded(LhsConstant))
      Expr = RhsExpr * *LhsConstant;
    else if (succeeded(RhsConstant))
      Expr = LhsExpr * *RhsConstant;
    else
      Expr = LhsExpr * RhsExpr;
    break;
  }
  case ReductionExprKind::FloorDiv: {
    FailureOr<int64_t> Divisor = constantAffineExpr(RhsExpr);
    if (failed(Divisor) || *Divisor <= 0)
      return failure();
    Expr = LhsExpr.floorDiv(*Divisor);
    break;
  }
  case ReductionExprKind::Mod: {
    FailureOr<int64_t> Divisor = constantAffineExpr(RhsExpr);
    if (failed(Divisor) || *Divisor <= 0)
      return failure();
    Expr = LhsExpr % *Divisor;
    break;
  }
  }

  Expr = simplifyAffineExpr(Expr, Shape->size(), Symbols.size());
  return TileExprImage{Expr, std::move(*Shape), std::move(Symbols)};
}

static FailureOr<TileExprImage> parseReductionTileExpr(Value Input) {
  MLIRContext *Context = Input.getContext();

  if (auto Range = Input.getDefiningOp<tile::MakeRangeOp>()) {
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    if (Shape.size() != 1)
      return failure();
    AffineExpr Expr = getAffineDimExpr(0, Context) + Range.getStart();
    return TileExprImage{Expr, std::move(Shape), {}};
  }

  if (auto Expand = Input.getDefiningOp<tile::ExpandDimsOp>()) {
    FailureOr<TileExprImage> Src = parseReductionTileExpr(Expand.getSrc());
    if (failed(Src))
      return failure();
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    SmallVector<AffineExpr, 4> Replacements;
    for (unsigned I = 0; I < Src->Shape.size(); ++I) {
      unsigned NewDim = I < static_cast<unsigned>(Expand.getAxis()) ? I : I + 1;
      Replacements.push_back(getAffineDimExpr(NewDim, Context));
    }
    AffineExpr Expr = Src->Expr.replaceDims(Replacements);
    Expr = simplifyAffineExpr(Expr, Shape.size(), Src->Symbols.size());
    return TileExprImage{Expr, std::move(Shape), std::move(Src->Symbols)};
  }

  if (auto Broadcast = Input.getDefiningOp<tile::BroadcastOp>()) {
    FailureOr<TileExprImage> Src = parseReductionTileExpr(Broadcast.getSrc());
    if (failed(Src))
      return failure();
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    if (Shape.size() != Src->Shape.size())
      return failure();
    return TileExprImage{Src->Expr, std::move(Shape),
                         std::move(Src->Symbols)};
  }

  if (auto Splat = Input.getDefiningOp<tile::SplatOp>()) {
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    if (FailureOr<TileExprImage> Src = parseReductionTileExpr(Splat.getSrc());
        succeeded(Src) && Src->Shape.empty())
      return TileExprImage{Src->Expr, std::move(Shape),
                           std::move(Src->Symbols)};
    if (std::optional<int64_t> Constant = constantInteger(Splat.getSrc()))
      return TileExprImage{getAffineConstantExpr(*Constant, Context),
                           std::move(Shape), {}};
    return TileExprImage{getAffineSymbolExpr(0, Context), std::move(Shape),
                         {Splat.getSrc()}};
  }

  if (auto Constant = Input.getDefiningOp<arith::ConstantOp>()) {
    auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
    if (!Attr)
      return failure();
    return TileExprImage{getAffineConstantExpr(Attr.getInt(), Context), {}, {}};
  }

  if (auto Cast = Input.getDefiningOp<arith::IndexCastOp>())
    return parseReductionTileExpr(Cast.getIn());
  if (auto Cast = Input.getDefiningOp<arith::ExtSIOp>())
    return parseReductionTileExpr(Cast.getIn());
  if (auto Cast = Input.getDefiningOp<arith::ExtUIOp>())
    return parseReductionTileExpr(Cast.getIn());
  if (auto Cast = Input.getDefiningOp<arith::TruncIOp>())
    return parseReductionTileExpr(Cast.getIn());

  Operation *Def = Input.getDefiningOp();
  if (isa_and_nonnull<arith::AddIOp>(Def))
    return parseReductionBinaryExpr(Input, ReductionExprKind::Add);
  if (isa_and_nonnull<arith::SubIOp>(Def))
    return parseReductionBinaryExpr(Input, ReductionExprKind::Sub);
  if (isa_and_nonnull<arith::MulIOp>(Def))
    return parseReductionBinaryExpr(Input, ReductionExprKind::Mul);
  if (isa_and_nonnull<arith::DivSIOp, arith::DivUIOp, arith::FloorDivSIOp>(Def))
    return parseReductionBinaryExpr(Input, ReductionExprKind::FloorDiv);
  if (isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(Def))
    return parseReductionBinaryExpr(Input, ReductionExprKind::Mod);

  if (!isa<RankedTensorType>(Input.getType()))
    return TileExprImage{getAffineSymbolExpr(0, Context), {}, {Input}};

  return failure();
}

static FailureOr<PointerImage> analyzePointer(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return analyzePointer(Trans.getSrc());
  if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
    if (isa<tile::PointerType>(Splat.getSrc().getType()))
      return analyzePointer(Splat.getSrc());

  auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>();
  if (!AddPtr) {
    MLIRContext *Context = Ptr.getContext();
    return PointerImage{
        Ptr, TileExprImage{getAffineConstantExpr(0, Context), {}, {}}};
  }

  FailureOr<PointerImage> Base = analyzePointer(AddPtr.getPtr());
  FailureOr<TileExprImage> Offset =
      parseReductionTileExpr(AddPtr.getOffset());
  if (failed(Base) || failed(Offset))
    return failure();

  FailureOr<TileExprImage> Total =
      mergeAdd(std::move(Base->Offset), std::move(*Offset));
  if (failed(Total))
    return failure();
  return PointerImage{Base->Base, std::move(*Total)};
}

static FailureOr<PointerImage> analyzePointerLegacy(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return analyzePointerLegacy(Trans.getSrc());
  if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
    if (isa<tile::PointerType>(Splat.getSrc().getType()))
      return analyzePointerLegacy(Splat.getSrc());

  auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>();
  if (!AddPtr) {
    MLIRContext *Context = Ptr.getContext();
    return PointerImage{
        Ptr, TileExprImage{getAffineConstantExpr(0, Context), {}, {}}};
  }

  FailureOr<PointerImage> Base = analyzePointerLegacy(AddPtr.getPtr());
  FailureOr<TileExprImage> Offset = analyzeTileExpr(AddPtr.getOffset());
  if (failed(Base) || failed(Offset))
    return failure();

  FailureOr<TileExprImage> Total =
      mergeAdd(std::move(Base->Offset), std::move(*Offset));
  if (failed(Total))
    return failure();
  return PointerImage{Base->Base, std::move(*Total)};
}

static Value pointerRoot(Value Ptr) {
  while (Ptr) {
    if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>()) {
      Ptr = AddPtr.getPtr();
      continue;
    }
    if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>()) {
      Ptr = Splat.getSrc();
      continue;
    }
    if (auto Trans = Ptr.getDefiningOp<tile::TransOp>()) {
      Ptr = Trans.getSrc();
      continue;
    }
    return Ptr;
  }
  return {};
}

static bool isLocalRoot(Value Root) {
  auto MakePtr = Root.getDefiningOp<tile::MakePtrOp>();
  return MakePtr && MakePtr->hasAttr("tile.alloca");
}

static std::optional<int64_t> splatConstantInteger(Value V) {
  if (auto Splat = V.getDefiningOp<tile::SplatOp>())
    return constantInteger(Splat.getSrc());
  return constantInteger(V);
}

static Value splatTo(OpBuilder &Builder, Location Loc, Value Scalar,
                     RankedTensorType ResultTy) {
  if (Scalar.getType() == ResultTy)
    return Scalar;
  return Builder.create<tile::SplatOp>(Loc, ResultTy, Scalar).getResult();
}

static Value emitMakeRange(OpBuilder &Builder, Location Loc, Type ElementTy,
                           int64_t Start, int64_t End) {
  Type ResultTy = RankedTensorType::get({End - Start}, ElementTy);
  return Builder
      .create<tile::MakeRangeOp>(Loc, ResultTy,
                                 Builder.getI32IntegerAttr(Start),
                                 Builder.getI32IntegerAttr(End))
      .getResult();
}

static Value emitRangeForShapeAxis(OpBuilder &Builder, Location Loc,
                                   Type ElementTy, ArrayRef<int64_t> Shape,
                                   unsigned Axis) {
  if (Axis >= Shape.size() || ShapedType::isDynamic(Shape[Axis]))
    return {};

  Value Range = emitMakeRange(Builder, Loc, ElementTy, 0, Shape[Axis]);
  if (Shape.size() == 1)
    return Range;

  SmallVector<int64_t, 4> CurrentShape{Shape[Axis]};
  for (unsigned Dim = 0; Dim < Shape.size(); ++Dim) {
    if (Dim == Axis)
      continue;
    CurrentShape.insert(CurrentShape.begin() + Dim, 1);
    Type ExpandedTy = RankedTensorType::get(CurrentShape, ElementTy);
    Range = Builder.create<tile::ExpandDimsOp>(Loc, ExpandedTy, Range,
                                               Builder.getI32IntegerAttr(Dim));
  }

  Type ResultTy = RankedTensorType::get(Shape, ElementTy);
  return Builder.create<tile::BroadcastOp>(Loc, ResultTy, Range).getResult();
}

static Value coerceIndexToShape(OpBuilder &Builder, Location Loc, Value Value,
                                ArrayRef<int64_t> Shape) {
  RankedTensorType TargetTy =
      RankedTensorType::get(Shape, Builder.getIndexType());
  if (Value.getType().isInteger(32) || Value.getType().isInteger(64))
    Value =
        Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(), Value);
  if (Value.getType() == TargetTy)
    return Value;
  if (isa<RankedTensorType>(Value.getType()))
    return {};
  return splatTo(Builder, Loc, Value, TargetTy);
}

static Value emitAffineExpr(OpBuilder &Builder, Location Loc, AffineExpr Expr,
                            ValueRange Symbols, ArrayRef<int64_t> Shape) {
  RankedTensorType TensorTy =
      RankedTensorType::get(Shape, Builder.getIndexType());
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>())
    return emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(), Shape,
                                 Dim.getPosition());
  if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>())
    return coerceIndexToShape(Builder, Loc, Symbols[Symbol.getPosition()],
                              Shape);
  if (auto Constant = Expr.dyn_cast<AffineConstantExpr>()) {
    Value Scalar =
        Builder.create<arith::ConstantIndexOp>(Loc, Constant.getValue());
    return splatTo(Builder, Loc, Scalar, TensorTy);
  }

  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return {};

  Value Lhs = emitAffineExpr(Builder, Loc, Binary.getLHS(), Symbols, Shape);
  Value Rhs = emitAffineExpr(Builder, Loc, Binary.getRHS(), Symbols, Shape);
  if (!Lhs || !Rhs)
    return {};

  switch (Binary.getKind()) {
  case AffineExprKind::Add:
    return Builder.create<arith::AddIOp>(Loc, Lhs, Rhs).getResult();
  case AffineExprKind::Mul:
    return Builder.create<arith::MulIOp>(Loc, Lhs, Rhs).getResult();
  case AffineExprKind::FloorDiv:
    return Builder.create<arith::FloorDivSIOp>(Loc, Lhs, Rhs).getResult();
  case AffineExprKind::Mod: {
    Value Quotient =
        Builder.create<arith::FloorDivSIOp>(Loc, Lhs, Rhs).getResult();
    Value Product = Builder.create<arith::MulIOp>(Loc, Quotient, Rhs);
    return Builder.create<arith::SubIOp>(Loc, Lhs, Product).getResult();
  }
  default:
    return {};
  }
}

static bool usesSymbol(AffineExpr Expr, unsigned Symbol) {
  if (auto Sym = Expr.dyn_cast<AffineSymbolExpr>())
    return Sym.getPosition() == Symbol;
  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return false;
  return usesSymbol(Binary.getLHS(), Symbol) ||
         usesSymbol(Binary.getRHS(), Symbol);
}

static bool isZeroAttr(Attribute Attr) {
  if (auto Int = dyn_cast<IntegerAttr>(Attr))
    return Int.getValue().isZero();
  if (auto Float = dyn_cast<FloatAttr>(Attr))
    return Float.getValue().isZero();
  if (auto Dense = dyn_cast<DenseElementsAttr>(Attr))
    return Dense.isSplat() && isZeroAttr(Dense.getSplatValue<Attribute>());
  return false;
}

static bool isOneAttr(Attribute Attr) {
  if (auto Int = dyn_cast<IntegerAttr>(Attr))
    return Int.getValue() == 1;
  if (auto Float = dyn_cast<FloatAttr>(Attr))
    return Float.getValue().isExactlyValue(1.0);
  if (auto Dense = dyn_cast<DenseElementsAttr>(Attr))
    return Dense.isSplat() && isOneAttr(Dense.getSplatValue<Attribute>());
  return false;
}

static bool isNegInfAttr(Attribute Attr) {
  auto Float = dyn_cast<FloatAttr>(Attr);
  return Float && Float.getValue().isInfinity() &&
         Float.getValue().isNegative();
}

static bool isPosInfAttr(Attribute Attr) {
  auto Float = dyn_cast<FloatAttr>(Attr);
  return Float && Float.getValue().isInfinity() &&
         !Float.getValue().isNegative();
}

static bool isSignedMinAttr(Attribute Attr) {
  if (auto Int = dyn_cast<IntegerAttr>(Attr))
    return Int.getValue().isMinSignedValue();
  if (auto Dense = dyn_cast<DenseElementsAttr>(Attr))
    return Dense.isSplat() && isSignedMinAttr(Dense.getSplatValue<Attribute>());
  return false;
}

static bool isSignedMaxAttr(Attribute Attr) {
  if (auto Int = dyn_cast<IntegerAttr>(Attr))
    return Int.getValue().isMaxSignedValue();
  if (auto Dense = dyn_cast<DenseElementsAttr>(Attr))
    return Dense.isSplat() && isSignedMaxAttr(Dense.getSplatValue<Attribute>());
  return false;
}

static Attribute constantAttr(Value Value) {
  if (auto Splat = Value.getDefiningOp<tile::SplatOp>())
    return constantAttr(Splat.getSrc());
  if (auto Expand = Value.getDefiningOp<tile::ExpandDimsOp>())
    return constantAttr(Expand.getSrc());
  if (auto Broadcast = Value.getDefiningOp<tile::BroadcastOp>())
    return constantAttr(Broadcast.getSrc());
  auto Constant = Value.getDefiningOp<arith::ConstantOp>();
  return Constant ? Constant.getValue() : Attribute();
}

static bool hasIdentityInit(Value Init, CombineKind Kind) {
  Attribute Attr = constantAttr(Init);
  if (!Attr)
    return false;

  switch (Kind) {
  case CombineKind::AddI:
  case CombineKind::AddF:
    return isZeroAttr(Attr);
  case CombineKind::MulI:
  case CombineKind::MulF:
    return isOneAttr(Attr);
  case CombineKind::MaximumF:
    return isNegInfAttr(Attr);
  case CombineKind::MinimumF:
    return isPosInfAttr(Attr);
  case CombineKind::MaxSI:
    return isSignedMinAttr(Attr);
  case CombineKind::MinSI:
    return isSignedMaxAttr(Attr);
  }
  llvm_unreachable("unknown combine kind");
}

static std::optional<std::pair<CombineKind, Value>>
matchCombiner(Value Yielded, Value AccArg) {
  Operation *Op = Yielded.getDefiningOp();
  if (!Op || Op->getNumOperands() != 2 || Op->getNumResults() != 1)
    return std::nullopt;

  Value Other;
  if (Op->getOperand(0) == AccArg)
    Other = Op->getOperand(1);
  else if (Op->getOperand(1) == AccArg)
    Other = Op->getOperand(0);
  else
    return std::nullopt;

  return llvm::TypeSwitch<Operation *,
                          std::optional<std::pair<CombineKind, Value>>>(Op)
      .Case<arith::AddIOp>(
          [&](auto) { return std::make_pair(CombineKind::AddI, Other); })
      .Case<arith::AddFOp>(
          [&](auto) { return std::make_pair(CombineKind::AddF, Other); })
      .Case<arith::MulIOp>(
          [&](auto) { return std::make_pair(CombineKind::MulI, Other); })
      .Case<arith::MulFOp>(
          [&](auto) { return std::make_pair(CombineKind::MulF, Other); })
      .Case<arith::MaximumFOp>(
          [&](auto) { return std::make_pair(CombineKind::MaximumF, Other); })
      .Case<arith::MinimumFOp>(
          [&](auto) { return std::make_pair(CombineKind::MinimumF, Other); })
      .Case<arith::MaxSIOp>(
          [&](auto) { return std::make_pair(CombineKind::MaxSI, Other); })
      .Case<arith::MinSIOp>(
          [&](auto) { return std::make_pair(CombineKind::MinSI, Other); })
      .Default([](Operation *) -> std::optional<std::pair<CombineKind, Value>> {
        return std::nullopt;
      });
}

static bool isAllowedLoopOp(Operation &Op) {
  return isa<arith::ConstantOp, arith::AddIOp, arith::AddFOp, arith::SubIOp,
             arith::SubFOp, arith::MulIOp, arith::MulFOp, arith::IndexCastOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::DivSIOp,
             arith::FloorDivSIOp,
             arith::ExtFOp, arith::TruncFOp, arith::SelectOp,
             arith::MaximumFOp, arith::MinimumFOp, arith::MaxSIOp,
             arith::MinSIOp, tile::AddPtrOp, tile::LoadOp, tile::SplatOp,
             tile::MakeRangeOp, tile::ExpandDimsOp, tile::BroadcastOp,
             tile::ExtractOp, tile::InsertOp>(&Op);
}

static void collectSlice(Value V, Block *Body,
                         llvm::SmallSetVector<Operation *, 16> &Slice) {
  Operation *Def = V.getDefiningOp();
  if (!Def || Def->getBlock() != Body || Slice.contains(Def))
    return;
  Slice.insert(Def);
  for (Value Operand : Def->getOperands())
    collectSlice(Operand, Body, Slice);
}

static bool loopBodyIsPureSlice(Block *Body, Value Yielded) {
  llvm::SmallSetVector<Operation *, 16> Slice;
  collectSlice(Yielded, Body, Slice);
  for (Operation &Op : Body->without_terminator()) {
    if (!Slice.contains(&Op) || !isAllowedLoopOp(Op))
      return false;
  }
  return true;
}

static bool sameIndices(ValueRange Lhs, ValueRange Rhs) {
  return Lhs.size() == Rhs.size() && llvm::equal(Lhs, Rhs);
}

static tile::LoadOp directLoadInput(Value Input) {
  if (auto Ext = Input.getDefiningOp<arith::ExtFOp>())
    Input = Ext.getIn();
  return Input.getDefiningOp<tile::LoadOp>();
}

static std::optional<std::pair<CombineKind, Value>>
matchProjectedCombiner(Value Yielded, Value AccArg,
                       RankedTensorType &ReduceTy,
                       SmallVectorImpl<Value> &InsertIndices) {
  auto Insert = Yielded.getDefiningOp<tile::InsertOp>();
  if (!Insert || Insert.getDest() != AccArg)
    return std::nullopt;

  Operation *CombineOp = Insert.getValue().getDefiningOp();
  if (!CombineOp || CombineOp->getNumOperands() != 2 ||
      CombineOp->getNumResults() != 1)
    return std::nullopt;

  for (Value Operand : CombineOp->getOperands()) {
    auto Extract = Operand.getDefiningOp<tile::ExtractOp>();
    if (!Extract || Extract.getSrc() != AccArg ||
        !sameIndices(Extract.getIndices(), Insert.getIndices()))
      continue;

    ReduceTy = dyn_cast<RankedTensorType>(Extract.getResult().getType());
    if (!ReduceTy)
      return std::nullopt;

    InsertIndices.assign(Insert.getIndices().begin(),
                         Insert.getIndices().end());
    return matchCombiner(Insert.getValue(), Extract.getResult());
  }

  return std::nullopt;
}

static bool dependsOn(Value V, Value Needle) {
  if (V == Needle)
    return true;
  Operation *Def = V.getDefiningOp();
  if (!Def)
    return false;
  return llvm::any_of(Def->getOperands(),
                      [&](Value Operand) { return dependsOn(Operand, Needle); });
}

static bool containsLoad(Value V) {
  Operation *Def = V.getDefiningOp();
  if (!Def)
    return false;
  if (isa<tile::LoadOp>(Def))
    return true;
  return llvm::any_of(Def->getOperands(), containsLoad);
}

static FailureOr<Value> buildLegacyExpandedLoad(OpBuilder &Builder,
                                                Location Loc,
                                                const ReductionMatch &Match) {
  tile::LoadOp Load = Match.Load;
  if (Match.LowerBound != 0 || Load.getMask() || Load.getOther())
    return failure();

  FailureOr<PointerImage> Ptr = analyzePointerLegacy(Load.getPtr());
  if (failed(Ptr))
    return failure();

  SmallVector<int64_t, 4> AccShape(Match.ReduceTy.getShape());
  if (!sameShape(Ptr->Offset.Shape, AccShape))
    return failure();

  auto It = llvm::find(Ptr->Offset.Symbols, Match.LoopIV);
  if (It == Ptr->Offset.Symbols.end())
    return failure();
  unsigned LoopSymbol = std::distance(Ptr->Offset.Symbols.begin(), It);
  if (!usesSymbol(Ptr->Offset.Expr, LoopSymbol))
    return failure();

  SmallVector<int64_t, 4> ExpandedShape = AccShape;
  ExpandedShape.push_back(Match.UpperBound);
  unsigned ReduceAxis = ExpandedShape.size() - 1;

  SmallVector<Value, 4> Symbols;
  for (Value Symbol : Ptr->Offset.Symbols) {
    if (Symbol != Match.LoopIV)
      Symbols.push_back(Symbol);
  }

  SmallVector<AffineExpr, 4> DimReplacements;
  DimReplacements.reserve(AccShape.size());
  for (unsigned Dim = 0; Dim < AccShape.size(); ++Dim)
    DimReplacements.push_back(getAffineDimExpr(Dim, Loc.getContext()));

  SmallVector<AffineExpr, 4> SymbolReplacements;
  SymbolReplacements.reserve(Ptr->Offset.Symbols.size());
  for (Value Symbol : Ptr->Offset.Symbols) {
    if (Symbol == Match.LoopIV) {
      SymbolReplacements.push_back(
          getAffineDimExpr(ReduceAxis, Loc.getContext()));
      continue;
    }
    auto SymIt = llvm::find(Symbols, Symbol);
    SymbolReplacements.push_back(getAffineSymbolExpr(
        std::distance(Symbols.begin(), SymIt), Loc.getContext()));
  }

  AffineExpr Expr = Ptr->Offset.Expr.replaceDimsAndSymbols(DimReplacements,
                                                           SymbolReplacements);
  Expr = simplifyAffineExpr(Expr, ExpandedShape.size(), Symbols.size());

  Value Offset = emitAffineExpr(Builder, Loc, Expr, Symbols, ExpandedShape);
  if (!Offset)
    return failure();

  auto OldPtrTy = dyn_cast<RankedTensorType>(Load.getPtr().getType());
  if (!OldPtrTy)
    return failure();
  Type PtrTy = RankedTensorType::get(ExpandedShape, OldPtrTy.getElementType());
  Value ExpandedPtr =
      Builder.create<tile::AddPtrOp>(Loc, PtrTy, Ptr->Base, Offset).getResult();

  Type ValueTy =
      RankedTensorType::get(ExpandedShape, Match.ReduceTy.getElementType());
  return Builder
      .create<tile::LoadOp>(Loc, ValueTy, ExpandedPtr, Value(), Value(),
                            Load.getCache(), Load.getEvict(),
                            Load.getIsVolatile())
      .getResult();
}

static Type elementType(Type Ty) {
  if (auto Tensor = dyn_cast<RankedTensorType>(Ty))
    return Tensor.getElementType();
  return Ty;
}

static bool hasShape(Value V, ArrayRef<int64_t> Shape) {
  auto Tensor = dyn_cast<RankedTensorType>(V.getType());
  return Tensor && sameShape(Tensor.getShape(), Shape);
}

static bool isExpandableElementwise(Operation *Op) {
  return isa<arith::AddIOp, arith::AddFOp, arith::SubIOp, arith::SubFOp,
             arith::MulIOp, arith::MulFOp, arith::DivSIOp,
             arith::FloorDivSIOp, arith::RemSIOp, arith::CmpIOp,
             arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::SelectOp,
             arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp,
             arith::TruncIOp, arith::ExtFOp, arith::TruncFOp>(Op);
}

struct ExpansionContext {
  Value LoopIV;
  int64_t LowerBound;
  int64_t ActualExtent;
  int64_t PaddedExtent;
  SmallVector<int64_t, 4> AccShape;
  SmallVector<int64_t, 4> ExpandedShape;
  llvm::DenseMap<Value, Value> Cache;

  unsigned reduceAxis() const { return AccShape.size(); }
};

static Value broadcastToExpanded(OpBuilder &Builder, Location Loc, Value V,
                                 ExpansionContext &Ctx) {
  if (!V)
    return {};
  if (hasShape(V, Ctx.ExpandedShape))
    return V;

  Type ElemTy = elementType(V.getType());
  Type ExpandedTy = RankedTensorType::get(Ctx.ExpandedShape, ElemTy);
  if (hasShape(V, Ctx.AccShape)) {
    SmallVector<int64_t, 4> SingletonShape(Ctx.AccShape);
    SingletonShape.push_back(1);
    Type SingletonTy = RankedTensorType::get(SingletonShape, ElemTy);
    Value Expanded =
        Builder.create<tile::ExpandDimsOp>(
                   Loc, SingletonTy, V,
                   Builder.getI32IntegerAttr(Ctx.reduceAxis()))
            .getResult();
    return Builder.create<tile::BroadcastOp>(Loc, ExpandedTy, Expanded)
        .getResult();
  }

  if (!isa<RankedTensorType>(V.getType()))
    return Builder.create<tile::SplatOp>(Loc, ExpandedTy, V).getResult();
  return {};
}

static FailureOr<Value> expandExprImage(OpBuilder &Builder, Location Loc,
                                        TileExprImage Image,
                                        ExpansionContext &Ctx) {
  if (!Image.Shape.empty() && !sameShape(Image.Shape, Ctx.AccShape) &&
      !sameShape(Image.Shape, Ctx.ExpandedShape))
    return failure();

  SmallVector<Value, 4> Symbols;
  for (Value Symbol : Image.Symbols) {
    if (Symbol != Ctx.LoopIV)
      Symbols.push_back(Symbol);
  }

  SmallVector<AffineExpr, 4> DimReplacements;
  DimReplacements.reserve(Image.Shape.size());
  for (unsigned Dim = 0; Dim < Image.Shape.size(); ++Dim)
    DimReplacements.push_back(getAffineDimExpr(Dim, Loc.getContext()));

  SmallVector<AffineExpr, 4> SymbolReplacements;
  SymbolReplacements.reserve(Image.Symbols.size());
  for (Value Symbol : Image.Symbols) {
    if (Symbol == Ctx.LoopIV) {
      AffineExpr LoopExpr = getAffineDimExpr(Ctx.reduceAxis(), Loc.getContext());
      if (Ctx.LowerBound != 0)
        LoopExpr = LoopExpr + Ctx.LowerBound;
      SymbolReplacements.push_back(LoopExpr);
      continue;
    }
    auto SymIt = llvm::find(Symbols, Symbol);
    SymbolReplacements.push_back(getAffineSymbolExpr(
        std::distance(Symbols.begin(), SymIt), Loc.getContext()));
  }

  AffineExpr Expr =
      Image.Expr.replaceDimsAndSymbols(DimReplacements, SymbolReplacements);
  Expr = simplifyAffineExpr(Expr, Ctx.ExpandedShape.size(), Symbols.size());
  Value Result = emitAffineExpr(Builder, Loc, Expr, Symbols, Ctx.ExpandedShape);
  if (!Result)
    return failure();
  return Result;
}

static FailureOr<Value> expandPointer(OpBuilder &Builder, Location Loc,
                                      Value Ptr, ExpansionContext &Ctx) {
  FailureOr<PointerImage> Image = analyzePointer(Ptr);
  if (failed(Image))
    return failure();
  FailureOr<Value> Offset =
      expandExprImage(Builder, Loc, std::move(Image->Offset), Ctx);
  if (failed(Offset))
    return failure();

  Type PtrTy = RankedTensorType::get(Ctx.ExpandedShape,
                                     elementType(Ptr.getType()));
  return Builder.create<tile::AddPtrOp>(Loc, PtrTy, Image->Base, *Offset)
      .getResult();
}

static Value buildPaddedValidMask(OpBuilder &Builder, Location Loc,
                                  ExpansionContext &Ctx) {
  if (Ctx.PaddedExtent == Ctx.ActualExtent)
    return {};
  Value Range = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                      Ctx.ExpandedShape, Ctx.reduceAxis());
  Value Bound =
      Builder.create<arith::ConstantIndexOp>(Loc, Ctx.ActualExtent);
  Bound = broadcastToExpanded(Builder, Loc, Bound, Ctx);
  return Builder.create<arith::CmpIOp>(Loc, arith::CmpIPredicate::slt, Range,
                                       Bound);
}

static Value buildZeroTensor(OpBuilder &Builder, Location Loc, Type ElementTy,
                             ArrayRef<int64_t> Shape) {
  Value Zero;
  if (ElementTy.isIndex()) {
    Zero = Builder.create<arith::ConstantIndexOp>(Loc, 0);
  } else {
    Attribute Attr = Builder.getZeroAttr(ElementTy);
    if (!Attr)
      return {};
    Zero = Builder.create<arith::ConstantOp>(Loc, cast<TypedAttr>(Attr));
  }
  Type TensorTy = RankedTensorType::get(Shape, ElementTy);
  return Builder.create<tile::SplatOp>(Loc, TensorTy, Zero).getResult();
}

static FailureOr<Value> expandValue(OpBuilder &Builder, Location Loc, Value V,
                                    ExpansionContext &Ctx);

static FailureOr<Value> expandLoad(OpBuilder &Builder, Location Loc,
                                   tile::LoadOp Load, ExpansionContext &Ctx) {
  FailureOr<Value> Ptr = expandPointer(Builder, Loc, Load.getPtr(), Ctx);
  if (failed(Ptr))
    return failure();
  FailureOr<Value> Mask;
  if (Load.getMask()) {
    Mask = expandValue(Builder, Loc, Load.getMask(), Ctx);
    if (failed(Mask))
      return failure();
  }
  if (Value Valid = buildPaddedValidMask(Builder, Loc, Ctx)) {
    if (Load.getMask()) {
      Mask = Builder.create<arith::AndIOp>(Loc, *Mask, Valid).getResult();
    } else {
      Mask = Valid;
    }
  }
  FailureOr<Value> Other;
  if (Load.getOther()) {
    Other = expandValue(Builder, Loc, Load.getOther(), Ctx);
    if (failed(Other))
      return failure();
  } else if (Load.getMask() || Ctx.PaddedExtent != Ctx.ActualExtent) {
    Other = buildZeroTensor(Builder, Loc, elementType(Load.getResult().getType()),
                            Ctx.ExpandedShape);
    if (failed(Other) || !*Other)
      return failure();
  }

  Type ResultTy =
      RankedTensorType::get(Ctx.ExpandedShape,
                            elementType(Load.getResult().getType()));
  return Builder
      .create<tile::LoadOp>(Loc, ResultTy, *Ptr,
                            (Load.getMask() ||
                             Ctx.PaddedExtent != Ctx.ActualExtent)
                                ? *Mask
                                : Value(),
                            (Load.getOther() ||
                             Load.getMask() ||
                             Ctx.PaddedExtent != Ctx.ActualExtent)
                                ? *Other
                                : Value(),
                            Load.getCache(), Load.getEvict(), Load.getIsVolatile())
      .getResult();
}

static FailureOr<Value> expandElementwise(OpBuilder &Builder, Location Loc,
                                          Operation *Op,
                                          ExpansionContext &Ctx) {
  SmallVector<Value, 4> Operands;
  Operands.reserve(Op->getNumOperands());
  bool NeedsExpandedType = false;
  for (Value Operand : Op->getOperands()) {
    FailureOr<Value> Expanded = expandValue(Builder, Loc, Operand, Ctx);
    if (failed(Expanded))
      return failure();
    if (hasShape(*Expanded, Ctx.ExpandedShape))
      NeedsExpandedType = true;
    Operands.push_back(*Expanded);
  }

  if (NeedsExpandedType) {
    for (Value &Operand : Operands) {
      if (!hasShape(Operand, Ctx.ExpandedShape))
        Operand = broadcastToExpanded(Builder, Loc, Operand, Ctx);
      if (!Operand)
        return failure();
    }
  }

  OperationState State(Loc, Op->getName());
  State.addOperands(Operands);
  State.addAttributes(Op->getAttrs());
  for (Type Ty : Op->getResultTypes()) {
    if (NeedsExpandedType)
      State.addTypes(RankedTensorType::get(Ctx.ExpandedShape, elementType(Ty)));
    else
      State.addTypes(Ty);
  }
  Operation *Expanded = Builder.create(State);
  if (Expanded->getNumResults() != 1)
    return failure();
  return Expanded->getResult(0);
}

static FailureOr<Value> expandValue(OpBuilder &Builder, Location Loc, Value V,
                                    ExpansionContext &Ctx) {
  auto It = Ctx.Cache.find(V);
  if (It != Ctx.Cache.end())
    return It->second;

  Value Result;
  if (V == Ctx.LoopIV) {
    Result = emitRangeForShapeAxis(Builder, Loc, V.getType(),
                                   Ctx.ExpandedShape, Ctx.reduceAxis());
    if (!Result)
      return failure();
    if (Ctx.LowerBound != 0) {
      Value Lower = Builder.create<arith::ConstantIndexOp>(Loc, Ctx.LowerBound);
      Lower = broadcastToExpanded(Builder, Loc, Lower, Ctx);
      Result = Builder.create<arith::AddIOp>(Loc, Result, Lower).getResult();
    }
  } else if (hasShape(V, Ctx.ExpandedShape)) {
    Result = V;
  } else if (auto Load = V.getDefiningOp<tile::LoadOp>()) {
    FailureOr<Value> Expanded = expandLoad(Builder, Loc, Load, Ctx);
    if (failed(Expanded))
      return failure();
    Result = *Expanded;
  } else if (auto Splat = V.getDefiningOp<tile::SplatOp>()) {
    FailureOr<Value> ExpandedSrc = expandValue(Builder, Loc, Splat.getSrc(), Ctx);
    if (failed(ExpandedSrc))
      return failure();
    if (hasShape(*ExpandedSrc, Ctx.ExpandedShape))
      Result = *ExpandedSrc;
    else
      Result = broadcastToExpanded(Builder, Loc, *ExpandedSrc, Ctx);
  } else if (Operation *Def = V.getDefiningOp();
             Def && isExpandableElementwise(Def)) {
    FailureOr<Value> Expanded = expandElementwise(Builder, Loc, Def, Ctx);
    if (failed(Expanded))
      return failure();
    Result = *Expanded;
  } else {
    Result = broadcastToExpanded(Builder, Loc, V, Ctx);
  }

  if (!Result)
    return failure();
  Ctx.Cache[V] = Result;
  return Result;
}

static Operation *createScalarCombiner(OpBuilder &Builder, Location Loc,
                                       CombineKind Kind, Value Lhs, Value Rhs) {
  switch (Kind) {
  case CombineKind::AddI:
    return Builder.create<arith::AddIOp>(Loc, Lhs, Rhs);
  case CombineKind::AddF:
    return Builder.create<arith::AddFOp>(Loc, Lhs, Rhs);
  case CombineKind::MulI:
    return Builder.create<arith::MulIOp>(Loc, Lhs, Rhs);
  case CombineKind::MulF:
    return Builder.create<arith::MulFOp>(Loc, Lhs, Rhs);
  case CombineKind::MaximumF:
    return Builder.create<arith::MaximumFOp>(Loc, Lhs, Rhs);
  case CombineKind::MinimumF:
    return Builder.create<arith::MinimumFOp>(Loc, Lhs, Rhs);
  case CombineKind::MaxSI:
    return Builder.create<arith::MaxSIOp>(Loc, Lhs, Rhs);
  case CombineKind::MinSI:
    return Builder.create<arith::MinSIOp>(Loc, Lhs, Rhs);
  }
  llvm_unreachable("unknown combine kind");
}

static Value buildIdentityScalar(OpBuilder &Builder, Location Loc,
                                 CombineKind Kind, Type Ty) {
  if (auto FloatTy = dyn_cast<FloatType>(Ty)) {
    const llvm::fltSemantics &Semantics = FloatTy.getFloatSemantics();
    switch (Kind) {
    case CombineKind::AddF:
      return Builder.create<arith::ConstantOp>(
          Loc, Builder.getFloatAttr(Ty, 0.0));
    case CombineKind::MulF:
      return Builder.create<arith::ConstantOp>(
          Loc, Builder.getFloatAttr(Ty, 1.0));
    case CombineKind::MaximumF:
      return Builder.create<arith::ConstantOp>(
          Loc, FloatAttr::get(Ty, APFloat::getInf(Semantics, true)));
    case CombineKind::MinimumF:
      return Builder.create<arith::ConstantOp>(
          Loc, FloatAttr::get(Ty, APFloat::getInf(Semantics, false)));
    default:
      break;
    }
  }

  auto IntTy = dyn_cast<IntegerType>(Ty);
  if (!IntTy && !Ty.isIndex())
    return {};
  unsigned Width = Ty.isIndex() ? 64 : IntTy.getWidth();
  switch (Kind) {
  case CombineKind::AddI:
    return Builder.create<arith::ConstantOp>(Loc, Builder.getZeroAttr(Ty));
  case CombineKind::MulI:
    return Builder.create<arith::ConstantOp>(
        Loc, Builder.getIntegerAttr(Ty, 1));
  case CombineKind::MaxSI:
    return Builder.create<arith::ConstantOp>(
        Loc, Builder.getIntegerAttr(Ty, APInt::getSignedMinValue(Width)));
  case CombineKind::MinSI:
    return Builder.create<arith::ConstantOp>(
        Loc, Builder.getIntegerAttr(Ty, APInt::getSignedMaxValue(Width)));
  default:
    return {};
  }
}

static Value buildIdentityTensor(OpBuilder &Builder, Location Loc,
                                 CombineKind Kind, Type ElementTy,
                                 ArrayRef<int64_t> Shape) {
  Value Scalar = buildIdentityScalar(Builder, Loc, Kind, ElementTy);
  if (!Scalar)
    return {};
  Type TensorTy = RankedTensorType::get(Shape, ElementTy);
  return Builder.create<tile::SplatOp>(Loc, TensorTy, Scalar).getResult();
}

static Value createReduce(OpBuilder &Builder, Location Loc,
                          const ReductionMatch &Match, Value ExpandedLoad) {
  OperationState State(Loc, "tt.reduce");
  State.addOperands(ExpandedLoad);
  State.addTypes(Match.ReduceTy);
  State.addAttribute("axis",
                     Builder.getI32IntegerAttr(Match.ReduceTy.getRank()));
  State.addRegion(std::make_unique<Region>());
  Operation *Reduce = Builder.create(State);

  Region &Combiner = Reduce->getRegion(0);
  auto *CombinerBlock = new mlir::Block();
  Combiner.push_back(CombinerBlock);
  Type ElementTy = Match.ReduceTy.getElementType();
  CombinerBlock->addArgument(ElementTy, Loc);
  CombinerBlock->addArgument(ElementTy, Loc);

  OpBuilder::InsertionGuard Guard(Builder);
  Builder.setInsertionPointToEnd(CombinerBlock);
  Operation *Combined = createScalarCombiner(Builder, Loc, Match.Kind,
                                             CombinerBlock->getArgument(0),
                                             CombinerBlock->getArgument(1));
  Builder.create<tile::ReduceReturnOp>(Loc, Combined->getResults());
  return Reduce->getResult(0);
}

static Value createSharedTreeReduce(OpBuilder &Builder, Location Loc,
                                    Value Input, CombineKind Kind) {
  auto InputTy = dyn_cast<RankedTensorType>(Input.getType());
  if (!InputTy || InputTy.getRank() != 1)
    return {};

  OperationState State(Loc, "tt.reduce");
  State.addOperands(Input);
  State.addTypes(InputTy.getElementType());
  State.addAttribute("axis", Builder.getI32IntegerAttr(0));
  State.addAttribute("tilelift.reduce.scope", Builder.getStringAttr("block"));
  State.addRegion(std::make_unique<Region>());
  Operation *Reduce = Builder.create(State);

  Region &Combiner = Reduce->getRegion(0);
  auto *CombinerBlock = new mlir::Block();
  Combiner.push_back(CombinerBlock);
  Type ElementTy = InputTy.getElementType();
  CombinerBlock->addArgument(ElementTy, Loc);
  CombinerBlock->addArgument(ElementTy, Loc);

  OpBuilder::InsertionGuard Guard(Builder);
  Builder.setInsertionPointToEnd(CombinerBlock);
  Operation *Combined = createScalarCombiner(Builder, Loc, Kind,
                                             CombinerBlock->getArgument(0),
                                             CombinerBlock->getArgument(1));
  Builder.create<tile::ReduceReturnOp>(Loc, Combined->getResults());
  return Reduce->getResult(0);
}

static std::optional<unsigned> log2IfPowerOfTwo(int64_t Value) {
  if (Value <= 0 || (Value & (Value - 1)) != 0)
    return std::nullopt;
  unsigned Log = 0;
  while (Value > 1) {
    Value >>= 1;
    ++Log;
  }
  return Log;
}

static std::optional<CombineKind> matchBinaryCombine(Value Combined, Value Lhs,
                                                     Value Rhs) {
  Operation *Op = Combined.getDefiningOp();
  if (!Op || Op->getNumOperands() != 2 || Op->getNumResults() != 1)
    return std::nullopt;
  if (!((Op->getOperand(0) == Lhs && Op->getOperand(1) == Rhs) ||
        (Op->getOperand(0) == Rhs && Op->getOperand(1) == Lhs)))
    return std::nullopt;

  return llvm::TypeSwitch<Operation *, std::optional<CombineKind>>(Op)
      .Case<arith::AddIOp>([&](auto) { return CombineKind::AddI; })
      .Case<arith::AddFOp>([&](auto) { return CombineKind::AddF; })
      .Case<arith::MulIOp>([&](auto) { return CombineKind::MulI; })
      .Case<arith::MulFOp>([&](auto) { return CombineKind::MulF; })
      .Case<arith::MaximumFOp>([&](auto) { return CombineKind::MaximumF; })
      .Case<arith::MinimumFOp>([&](auto) { return CombineKind::MinimumF; })
      .Case<arith::MaxSIOp>([&](auto) { return CombineKind::MaxSI; })
      .Case<arith::MinSIOp>([&](auto) { return CombineKind::MinSI; })
      .Default([](Operation *) -> std::optional<CombineKind> {
        return std::nullopt;
      });
}

static bool matchRangeLessThanStride(Value Mask, Value Range, Value &Stride) {
  auto Cmp = Mask.getDefiningOp<arith::CmpIOp>();
  if (!Cmp || Cmp.getPredicate() != arith::CmpIPredicate::slt)
    return false;
  if (!sameIgnoringIndexCasts(Cmp.getLhs(), Range))
    return false;
  Stride = Cmp.getRhs();
  return true;
}

static bool matchRangePlusStride(Value Offset, Value Range, Value Stride) {
  Operation *Def = stripIndexCasts(Offset).getDefiningOp();
  auto Add = dyn_cast_or_null<arith::AddIOp>(Def);
  if (!Add)
    return false;
  Value Lhs = stripIndexCasts(Add.getLhs());
  Value Rhs = stripIndexCasts(Add.getRhs());
  Value StrippedRange = stripIndexCasts(Range);
  Value StrippedStride = stripIndexCasts(Stride);
  return (Lhs == StrippedRange && Rhs == StrippedStride) ||
         (Lhs == StrippedStride && Rhs == StrippedRange);
}

static bool sameStrideValue(Value Lhs, Value Rhs) {
  if (sameIgnoringIndexCasts(Lhs, Rhs))
    return true;
  Lhs = stripSplatAndIndexCasts(Lhs);
  Rhs = stripSplatAndIndexCasts(Rhs);
  if (Lhs == Rhs)
    return true;
  auto LhsLoad = Lhs.getDefiningOp<tile::LoadOp>();
  auto RhsLoad = Rhs.getDefiningOp<tile::LoadOp>();
  return LhsLoad && RhsLoad && LhsLoad.getPtr() == RhsLoad.getPtr();
}

static tile::LoadOp getStrideLoad(Value Stride) {
  return stripSplatAndIndexCasts(Stride).getDefiningOp<tile::LoadOp>();
}

static bool matchStrideHalve(Value NewStride, Value OldStride) {
  Operation *Def = NewStride.getDefiningOp();
  if (!Def)
    return false;

  if (auto Div = dyn_cast<arith::DivSIOp>(Def)) {
    std::optional<int64_t> Divisor = splatConstantInteger(Div.getRhs());
    return sameStrideValue(Div.getLhs(), OldStride) && Divisor && *Divisor == 2;
  }
  if (auto Shift = dyn_cast<arith::ShRSIOp>(Def)) {
    std::optional<int64_t> Amount = splatConstantInteger(Shift.getRhs());
    return sameStrideValue(Shift.getLhs(), OldStride) && Amount && *Amount == 1;
  }
  if (auto Shift = dyn_cast<arith::ShRUIOp>(Def)) {
    std::optional<int64_t> Amount = splatConstantInteger(Shift.getRhs());
    return sameStrideValue(Shift.getLhs(), OldStride) && Amount && *Amount == 1;
  }
  return false;
}

static tile::StoreOp findPreviousStoreToPtr(Operation *Before, Value Ptr) {
  for (Operation *Op = Before->getPrevNode(); Op; Op = Op->getPrevNode()) {
    if (auto Store = dyn_cast<tile::StoreOp>(Op))
      if (Store.getPtr() == Ptr)
        return Store;
  }
  return {};
}

static bool isLoadFromLocalZero(tile::LoadOp Load, Value Base) {
  FailureOr<PointerImage> Ptr = analyzePointer(Load.getPtr());
  if (failed(Ptr) || Ptr->Base != Base || !Ptr->Offset.Shape.empty())
    return false;
  FailureOr<int64_t> Constant = constantAffineExpr(Ptr->Offset.Expr);
  return succeeded(Constant) && *Constant == 0;
}

static tile::LoadOp findFollowingZeroLoadBeforeStore(Operation *After,
                                                     Value Base) {
  Block *Block = After->getBlock();
  if (!Block)
    return {};
  for (auto It = std::next(After->getIterator()); It != Block->end(); ++It) {
    Operation &Op = *It;
    if (auto Load = dyn_cast<tile::LoadOp>(Op))
      if (isLoadFromLocalZero(Load, Base))
        return Load;
    if (auto Store = dyn_cast<tile::StoreOp>(Op))
      if (pointerRoot(Store.getPtr()) == Base)
        return {};
  }
  return {};
}

static std::optional<SharedTreeReductionMatch>
matchSharedTreeReduction(scf::ForOp For) {
  if (!For.getInitArgs().empty() || For.getNumResults() != 0)
    return std::nullopt;

  std::optional<int64_t> Lower = constantIndexOrInteger(For.getLowerBound());
  std::optional<int64_t> Upper = constantIndexOrInteger(For.getUpperBound());
  std::optional<int64_t> Step = constantIndexOrInteger(For.getStep());
  if (!Lower || !Upper || !Step || *Lower != 0 || *Step != 1 || *Upper <= 0)
    return std::nullopt;

  SmallVector<tile::StoreOp, 4> Stores;
  for (Operation &Op : For.getBody()->without_terminator()) {
    if (auto Store = dyn_cast<tile::StoreOp>(Op))
      Stores.push_back(Store);
  }

  for (tile::StoreOp Store : Stores) {
    if (!Store.getMask())
      continue;
    auto StorePtr = Store.getPtr().getDefiningOp<tile::AddPtrOp>();
    if (!StorePtr)
      continue;
    Value Base = pointerRoot(Store.getPtr());
    if (!isLocalRoot(Base))
      continue;

    auto StorePtrTy = dyn_cast<RankedTensorType>(Store.getPtr().getType());
    auto ValueTy = dyn_cast<RankedTensorType>(Store.getValue().getType());
    if (!StorePtrTy || !ValueTy || StorePtrTy.getRank() != 1 ||
        !sameShape(StorePtrTy.getShape(), ValueTy.getShape()))
      continue;
    int64_t Lanes = StorePtrTy.getDimSize(0);
    std::optional<unsigned> LogLanes = log2IfPowerOfTwo(Lanes);
    if (!LogLanes || *Upper != static_cast<int64_t>(*LogLanes))
      continue;

    Value Range = StorePtr.getOffset();
    Value Stride;
    if (!matchRangeLessThanStride(Store.getMask(), Range, Stride))
      continue;
    auto StrideLoad = getStrideLoad(Stride);
    if (!StrideLoad)
      continue;

    Operation *CombineOp = Store.getValue().getDefiningOp();
    if (!CombineOp || CombineOp->getNumOperands() != 2)
      continue;

    tile::LoadOp LoadA = CombineOp->getOperand(0).getDefiningOp<tile::LoadOp>();
    tile::LoadOp LoadB = CombineOp->getOperand(1).getDefiningOp<tile::LoadOp>();
    if (!LoadA || !LoadB || LoadA.getMask() != Store.getMask() ||
        LoadB.getMask() != Store.getMask())
      continue;

    tile::LoadOp CurrentLoad;
    tile::LoadOp ShiftedLoad;
    if (LoadA.getPtr() == Store.getPtr()) {
      CurrentLoad = LoadA;
      ShiftedLoad = LoadB;
    } else if (LoadB.getPtr() == Store.getPtr()) {
      CurrentLoad = LoadB;
      ShiftedLoad = LoadA;
    } else {
      continue;
    }
    (void)CurrentLoad;

    auto ShiftedPtr = ShiftedLoad.getPtr().getDefiningOp<tile::AddPtrOp>();
    if (!ShiftedPtr || pointerRoot(ShiftedLoad.getPtr()) != Base ||
        !matchRangePlusStride(ShiftedPtr.getOffset(), Range, Stride))
      continue;

    std::optional<CombineKind> Kind =
        matchBinaryCombine(Store.getValue(), LoadA.getResult(),
                           LoadB.getResult());
    if (!Kind)
      continue;

    tile::StoreOp StrideUpdate;
    for (tile::StoreOp OtherStore : Stores) {
      if (OtherStore == Store || OtherStore.getPtr() != StrideLoad.getPtr())
        continue;
      if (matchStrideHalve(OtherStore.getValue(), Stride)) {
        StrideUpdate = OtherStore;
        break;
      }
    }
    if (!StrideUpdate)
      continue;

    tile::StoreOp InitStore = findPreviousStoreToPtr(For, Store.getPtr());
    tile::StoreOp StrideInitStore =
        findPreviousStoreToPtr(For, StrideLoad.getPtr());
    if (!InitStore || !StrideInitStore)
      continue;
    std::optional<int64_t> InitialStride =
        splatConstantInteger(StrideInitStore.getValue());
    if (!InitialStride || *InitialStride != Lanes / 2)
      continue;

    auto InitTy = dyn_cast<RankedTensorType>(InitStore.getValue().getType());
    if (!InitTy || !sameShape(InitTy.getShape(), ValueTy.getShape()) ||
        InitTy.getElementType() != ValueTy.getElementType())
      continue;

    tile::LoadOp FinalLoad = findFollowingZeroLoadBeforeStore(For, Base);
    if (!FinalLoad || FinalLoad.getResult().getType() != ValueTy.getElementType())
      continue;

    return SharedTreeReductionMatch{InitStore, StrideInitStore, FinalLoad,
                                    InitStore.getValue(), *Kind};
  }

  return std::nullopt;
}

static bool rewriteSharedTreeReduction(scf::ForOp For,
                                       SharedTreeReductionMatch Match) {
  OpBuilder Builder(For);
  Value Reduce =
      createSharedTreeReduce(Builder, For.getLoc(), Match.Input, Match.Kind);
  if (!Reduce)
    return false;

  Match.FinalLoad.getResult().replaceAllUsesWith(Reduce);
  Match.FinalLoad.erase();
  For.erase();
  Match.InitStore.erase();
  Match.StrideInitStore.erase();
  return true;
}

template <typename ForOpT>
static bool rewriteLoop(ForOpT For, const ReductionMatch &Match) {
  OpBuilder Builder(For);
  if (!Match.UseGenericExpansion) {
    FailureOr<Value> ExpandedLoad =
        buildLegacyExpandedLoad(Builder, For.getLoc(), Match);
    if (failed(ExpandedLoad))
      return false;

    Value Reduce = createReduce(Builder, For.getLoc(), Match, *ExpandedLoad);
    Value Replacement = Reduce;
    if (!Match.InsertIndices.empty()) {
      Replacement = Builder
                        .create<tile::InsertOp>(For.getLoc(),
                                                For.getResult(0).getType(),
                                                Reduce, Match.Init,
                                                Match.InsertIndices)
                        .getResult();
    }
    For.getResult(0).replaceAllUsesWith(Replacement);
    For.erase();
    return true;
  }

  ExpansionContext Ctx;
  Ctx.LoopIV = Match.LoopIV;
  Ctx.LowerBound = Match.LowerBound;
  Ctx.ActualExtent = Match.UpperBound - Match.LowerBound;
  Ctx.PaddedExtent = ((Ctx.ActualExtent + 3) / 4) * 4;
  llvm::append_range(Ctx.AccShape, Match.ReduceTy.getShape());
  Ctx.ExpandedShape = Ctx.AccShape;
  Ctx.ExpandedShape.push_back(Ctx.PaddedExtent);
  FailureOr<Value> ExpandedInput =
      expandValue(Builder, For.getLoc(), Match.Input, Ctx);
  if (failed(ExpandedInput))
    return false;

  Value ReduceInput = *ExpandedInput;
  if (Ctx.PaddedExtent != Ctx.ActualExtent) {
    Value Valid = buildPaddedValidMask(Builder, For.getLoc(), Ctx);
    Value Identity =
        buildIdentityTensor(Builder, For.getLoc(), Match.Kind,
                            Match.ReduceTy.getElementType(), Ctx.ExpandedShape);
    if (!Valid || !Identity)
      return false;
    ReduceInput =
        Builder.create<arith::SelectOp>(For.getLoc(), Valid, ReduceInput,
                                        Identity)
            .getResult();
  }

  Value Reduce = createReduce(Builder, For.getLoc(), Match, ReduceInput);
  Value Replacement = Reduce;
  if (!Match.InitIsIdentity && Match.InsertIndices.empty()) {
    Operation *Combined =
        createScalarCombiner(Builder, For.getLoc(), Match.Kind, Match.Init,
                             Reduce);
    Replacement = Combined->getResult(0);
  }
  if (!Match.InsertIndices.empty()) {
    Replacement = Builder
                      .create<tile::InsertOp>(For.getLoc(),
                                              For.getResult(0).getType(),
                                              Reduce, Match.Init,
                                              Match.InsertIndices)
                      .getResult();
  }
  For.getResult(0).replaceAllUsesWith(Replacement);
  For.erase();
  return true;
}

static std::optional<ReductionMatch> matchAffineFor(affine::AffineForOp For) {
  if (For.getRegionIterArgs().size() != 1 || For.getNumResults() != 1 ||
      !For.hasConstantLowerBound() || !For.hasConstantUpperBound() ||
      For.getStep() != 1)
    return std::nullopt;
  int64_t Extent = For.getConstantUpperBound() - For.getConstantLowerBound();
  if (Extent <= 0)
    return std::nullopt;

  auto Yield = dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
  if (!Yield || Yield.getNumOperands() != 1)
    return std::nullopt;

  BlockArgument AccArg = For.getRegionIterArgs().front();
  RankedTensorType ReduceTy;
  SmallVector<Value, 4> InsertIndices;
  auto Combiner = matchCombiner(Yield.getOperand(0), AccArg);
  if (!Combiner)
    Combiner =
        matchProjectedCombiner(Yield.getOperand(0), AccArg, ReduceTy,
                               InsertIndices);
  if (!Combiner)
    return std::nullopt;

  if (!ReduceTy)
    ReduceTy = dyn_cast<RankedTensorType>(For.getResult(0).getType());
  bool InitIsIdentity = hasIdentityInit(For.getInits().front(), Combiner->first);
  tile::LoadOp Load = directLoadInput(Combiner->second);
  bool UseGenericExpansion = ReduceTy && ReduceTy.getRank() >= 2;
  if (!ReduceTy || !InitIsIdentity || !Load ||
      !containsLoad(Combiner->second) ||
      !dependsOn(Combiner->second, For.getInductionVar()) ||
      !loopBodyIsPureSlice(For.getBody(), Yield.getOperand(0)))
    return std::nullopt;
  if (!UseGenericExpansion &&
      (Load.getResult().getType() != ReduceTy || Load.getMask() ||
       Load.getOther() || For.getConstantLowerBound() != 0))
    return std::nullopt;

  return ReductionMatch{For.getInductionVar(),
                        AccArg,
                        For.getInits().front(),
                        Combiner->second,
                        Yield.getOperand(0),
                        For.getConstantLowerBound(),
                        For.getConstantUpperBound(),
                        ReduceTy,
                        Combiner->first,
                        Yield.getOperand(0).getDefiningOp(),
                        Load,
                        std::move(InsertIndices),
                        InitIsIdentity,
                        UseGenericExpansion};
}

static std::optional<int64_t> constantIndexOrInteger(Value V) {
  APInt Int;
  if (matchPattern(V, m_ConstantInt(&Int)))
    return Int.getSExtValue();
  return std::nullopt;
}

static std::optional<ReductionMatch> matchScfFor(scf::ForOp For) {
  if (For.getRegionIterArgs().size() != 1 || For.getNumResults() != 1)
    return std::nullopt;

  std::optional<int64_t> Lower = constantIndexOrInteger(For.getLowerBound());
  std::optional<int64_t> Upper = constantIndexOrInteger(For.getUpperBound());
  std::optional<int64_t> Step = constantIndexOrInteger(For.getStep());
  if (!Lower || !Upper || !Step || *Lower != 0 || *Step != 1)
    return std::nullopt;
  int64_t Extent = *Upper - *Lower;
  if (Extent <= 0)
    return std::nullopt;

  auto Yield = dyn_cast<scf::YieldOp>(For.getBody()->getTerminator());
  if (!Yield || Yield.getNumOperands() != 1)
    return std::nullopt;

  BlockArgument AccArg = For.getRegionIterArgs().front();
  RankedTensorType ReduceTy;
  SmallVector<Value, 4> InsertIndices;
  auto Combiner = matchCombiner(Yield.getOperand(0), AccArg);
  if (!Combiner)
    Combiner =
        matchProjectedCombiner(Yield.getOperand(0), AccArg, ReduceTy,
                               InsertIndices);
  if (!Combiner)
    return std::nullopt;

  if (!ReduceTy)
    ReduceTy = dyn_cast<RankedTensorType>(For.getResult(0).getType());
  bool InitIsIdentity =
      hasIdentityInit(For.getInitArgs().front(), Combiner->first);
  tile::LoadOp Load = directLoadInput(Combiner->second);
  bool UseGenericExpansion = ReduceTy && ReduceTy.getRank() >= 2;
  if (!ReduceTy || !InitIsIdentity || !Load ||
      !containsLoad(Combiner->second) ||
      !dependsOn(Combiner->second, For.getInductionVar()) ||
      !loopBodyIsPureSlice(For.getBody(), Yield.getOperand(0)))
    return std::nullopt;
  if (!UseGenericExpansion &&
      (Load.getResult().getType() != ReduceTy || Load.getMask() ||
       Load.getOther() || *Lower != 0))
    return std::nullopt;

  return ReductionMatch{For.getInductionVar(),
                        AccArg,
                        For.getInitArgs().front(),
                        Combiner->second,
                        Yield.getOperand(0),
                        *Lower,
                        *Upper,
                        ReduceTy,
                        Combiner->first,
                        Yield.getOperand(0).getDefiningOp(),
                        Load,
                        std::move(InsertIndices),
                        InitIsIdentity,
                        UseGenericExpansion};
}

class LoopReductionRecognizer {
public:
  explicit LoopReductionRecognizer(func::FuncOp Func) : Func(Func) {}

  bool run() {
    SmallVector<affine::AffineForOp, 8> AffineLoops;
    SmallVector<scf::ForOp, 8> ScfLoops;
    Func.walk([&](affine::AffineForOp For) { AffineLoops.push_back(For); });
    Func.walk([&](scf::ForOp For) { ScfLoops.push_back(For); });

    for (affine::AffineForOp For : llvm::reverse(AffineLoops)) {
      if (!For->getBlock())
        continue;
      if (std::optional<ReductionMatch> Match = matchAffineFor(For))
        Changed |= rewriteLoop(For, *Match);
    }
    for (scf::ForOp For : llvm::reverse(ScfLoops)) {
      if (!For->getBlock())
        continue;
      if (std::optional<SharedTreeReductionMatch> Match =
              matchSharedTreeReduction(For)) {
        Changed |= rewriteSharedTreeReduction(For, *Match);
        continue;
      }
      if (std::optional<ReductionMatch> Match = matchScfFor(For))
        Changed |= rewriteLoop(For, *Match);
    }
    return Changed;
  }

private:
  func::FuncOp Func;
  bool Changed = false;
};

class TileLiftRecognizeLoopReductionsPass
    : public PassWrapper<TileLiftRecognizeLoopReductionsPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      TileLiftRecognizeLoopReductionsPass)

  StringRef getArgument() const final {
    return "tilelift-recognize-loop-reductions";
  }

  StringRef getDescription() const final {
    return "Recognize simple Tile IR loop-carried reductions.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, arith::ArithDialect,
                    func::FuncDialect, scf::SCFDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    for (func::FuncOp Func : getOperation().getOps<func::FuncOp>()) {
      if (!Func.isDeclaration())
        LoopReductionRecognizer(Func).run();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftRecognizeLoopReductionsPass() {
  return std::make_unique<TileLiftRecognizeLoopReductionsPass>();
}

} // namespace tile_lift
