#include "TileLift/Passes.h"

#include "TileLift/AccessAnalysis.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

static tile::AddPtrOp addPtr(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return addPtr(Trans.getSrc());
  return Ptr.getDefiningOp<tile::AddPtrOp>();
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
    Range = Builder.create<tile::ExpandDimsOp>(
        Loc, ExpandedTy, Range, Builder.getI32IntegerAttr(Dim));
  }

  Type ResultTy = RankedTensorType::get(Shape, ElementTy);
  return Builder.create<tile::BroadcastOp>(Loc, ResultTy, Range).getResult();
}

static Value coerceIndexToShape(OpBuilder &Builder, Location Loc, Value Value,
                                ArrayRef<int64_t> Shape) {
  RankedTensorType TargetTy =
      RankedTensorType::get(Shape, Builder.getIndexType());
  if (Value.getType().isInteger(32) || Value.getType().isInteger(64))
    Value = Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(),
                                               Value);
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

static void collectDims(AffineExpr Expr, llvm::SmallBitVector &Dims) {
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
    if (Dim.getPosition() < Dims.size())
      Dims.set(Dim.getPosition());
    return;
  }
  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return;
  collectDims(Binary.getLHS(), Dims);
  collectDims(Binary.getRHS(), Dims);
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

static Value loadValue(Value Value) {
  if (auto Ext = Value.getDefiningOp<arith::ExtFOp>())
    return Ext.getIn();
  return Value;
}

static FailureOr<TileExprImage> transposeTileExpr(TileExprImage Image,
                                                  ArrayRef<int32_t> Order) {
  if (Order.empty())
    return Image;
  if (Order.size() != Image.Shape.size())
    return failure();

  SmallVector<int64_t, 4> Shape;
  Shape.reserve(Order.size());
  for (int32_t Axis : Order) {
    if (Axis < 0 || static_cast<unsigned>(Axis) >= Image.Shape.size())
      return failure();
    Shape.push_back(Image.Shape[Axis]);
  }

  SmallVector<AffineExpr, 4> DimReplacements(Order.size());
  for (auto It : llvm::enumerate(Order))
    DimReplacements[It.value()] =
        getAffineDimExpr(It.index(), Image.Expr.getContext());
  Image.Expr = simplifyAffineExpr(Image.Expr.replaceDims(DimReplacements),
                                  Shape.size(), Image.Symbols.size());
  Image.Shape = std::move(Shape);
  return Image;
}

static FailureOr<TileExprImage> loadOffset(Value Input, tile::LoadOp &Load) {
  Value Source = loadValue(Input);
  SmallVector<int32_t, 4> Order;
  if (auto Trans = Source.getDefiningOp<tile::TransOp>()) {
    llvm::append_range(Order, Trans.getOrder());
    Source = Trans.getSrc();
  }

  Load = Source.getDefiningOp<tile::LoadOp>();
  if (!Load || Load.getMask() || Load.getOther())
    return failure();

  tile::AddPtrOp Ptr = addPtr(Load.getPtr());
  if (!Ptr)
    return failure();

  FailureOr<TileExprImage> Offset = analyzeTileExpr(Ptr.getOffset());
  if (failed(Offset))
    return failure();
  if (!Order.empty())
    return transposeTileExpr(std::move(*Offset), Order);
  return Offset;
}

struct DotLoad {
  tile::LoadOp Load;
  TileExprImage Offset;
  unsigned ResultAxis;
};

struct DotCombiner {
  Value Lhs;
  Value Rhs;
};

static std::optional<DotCombiner> matchDotCombiner(Value Yielded,
                                                   BlockArgument AccArg) {
  if (auto Fma = Yielded.getDefiningOp<math::FmaOp>()) {
    if (Fma.getC() != AccArg)
      return std::nullopt;
    return DotCombiner{Fma.getA(), Fma.getB()};
  }

  auto Add = Yielded.getDefiningOp<arith::AddFOp>();
  if (!Add)
    return std::nullopt;

  Value MulValue;
  if (Add.getLhs() == AccArg)
    MulValue = Add.getRhs();
  else if (Add.getRhs() == AccArg)
    MulValue = Add.getLhs();
  else
    return std::nullopt;

  auto Mul = MulValue.getDefiningOp<arith::MulFOp>();
  if (!Mul)
    return std::nullopt;
  return DotCombiner{Mul.getLhs(), Mul.getRhs()};
}

static std::optional<DotLoad> matchDotOffset(tile::LoadOp Load,
                                             TileExprImage Offset, Value LoopIV,
                                             ArrayRef<int64_t> ResultShape) {
  if (Offset.Shape != ResultShape)
    return std::nullopt;

  auto It = llvm::find(Offset.Symbols, LoopIV);
  if (It == Offset.Symbols.end())
    return std::nullopt;
  unsigned LoopSymbol = std::distance(Offset.Symbols.begin(), It);
  if (!usesSymbol(Offset.Expr, LoopSymbol))
    return std::nullopt;

  llvm::SmallBitVector Dims(ResultShape.size());
  collectDims(Offset.Expr, Dims);
  if (Dims.count() != 1)
    return std::nullopt;

  return DotLoad{Load, std::move(Offset), static_cast<unsigned>(Dims.find_first())};
}

static std::optional<DotLoad> matchDotLoad(Value Input, Value LoopIV,
                                           ArrayRef<int64_t> ResultShape) {
  tile::LoadOp Load;
  FailureOr<TileExprImage> Offset = loadOffset(Input, Load);
  if (failed(Offset))
    return std::nullopt;
  return matchDotOffset(Load, std::move(*Offset), LoopIV, ResultShape);
}

static std::optional<DotLoad>
matchProjectedDotLoad(Value Input, Value LoopIV, ArrayRef<int64_t> ResultShape) {
  Input = loadValue(Input);
  auto Broadcast = Input.getDefiningOp<tile::BroadcastOp>();
  if (!Broadcast)
    return std::nullopt;
  auto Expand = Broadcast.getSrc().getDefiningOp<tile::ExpandDimsOp>();
  if (!Expand)
    return std::nullopt;
  auto Extract = Expand.getSrc().getDefiningOp<tile::ExtractOp>();
  if (!Extract || Extract.getIndices().size() != 1 ||
      Extract.getIndices().front() != LoopIV)
    return std::nullopt;

  unsigned ExpandedAxis = Expand.getAxis();
  if (ExpandedAxis >= ResultShape.size())
    return std::nullopt;

  tile::LoadOp Load;
  FailureOr<TileExprImage> SourceOffset = loadOffset(Extract.getSrc(), Load);
  if (failed(SourceOffset) || SourceOffset->Shape.size() != ResultShape.size())
    return std::nullopt;

  SmallVector<Value, 4> Symbols(SourceOffset->Symbols.begin(),
                                SourceOffset->Symbols.end());
  if (!llvm::is_contained(Symbols, LoopIV))
    Symbols.push_back(LoopIV);

  SmallVector<AffineExpr, 4> DimReplacements;
  unsigned SourceDim = 0;
  MLIRContext *Context = Input.getContext();
  for (unsigned Dim = 0; Dim < SourceOffset->Shape.size(); ++Dim) {
    if (Dim + 1 == SourceOffset->Shape.size()) {
      auto It = llvm::find(Symbols, LoopIV);
      DimReplacements.push_back(
          getAffineSymbolExpr(std::distance(Symbols.begin(), It), Context));
      continue;
    }
    while (SourceDim == ExpandedAxis)
      ++SourceDim;
    DimReplacements.push_back(getAffineDimExpr(SourceDim++, Context));
  }

  SmallVector<AffineExpr, 4> SymbolReplacements;
  for (Value Symbol : SourceOffset->Symbols) {
    auto It = llvm::find(Symbols, Symbol);
    SymbolReplacements.push_back(
        getAffineSymbolExpr(std::distance(Symbols.begin(), It), Context));
  }

  AffineExpr Expr = SourceOffset->Expr.replaceDimsAndSymbols(
      DimReplacements, SymbolReplacements);
  Expr = simplifyAffineExpr(Expr, ResultShape.size(), Symbols.size());

  TileExprImage Offset{Expr, SmallVector<int64_t, 4>(ResultShape),
                       std::move(Symbols)};
  return matchDotOffset(Load, std::move(Offset), LoopIV, ResultShape);
}

static Value buildDotOperand(OpBuilder &Builder, Location Loc, DotLoad Operand,
                             Value LoopIV, ArrayRef<int64_t> Shape,
                             unsigned ResultAxis, unsigned NonKAxis,
                             unsigned KAxis, int64_t KExtent) {
  SmallVector<int64_t, 2> OperandShape(2);
  OperandShape[NonKAxis] = Shape[ResultAxis];
  OperandShape[KAxis] = KExtent;

  SmallVector<Value, 4> Symbols;
  for (Value Symbol : Operand.Offset.Symbols) {
    if (Symbol != LoopIV)
      Symbols.push_back(Symbol);
  }

  SmallVector<AffineExpr, 4> DimReplacements;
  DimReplacements.reserve(Operand.Offset.Shape.size());
  for (unsigned Dim = 0; Dim < Operand.Offset.Shape.size(); ++Dim) {
    if (Dim == ResultAxis)
      DimReplacements.push_back(getAffineDimExpr(NonKAxis, Loc.getContext()));
    else
      DimReplacements.push_back(getAffineConstantExpr(0, Loc.getContext()));
  }

  SmallVector<AffineExpr, 4> SymbolReplacements;
  SymbolReplacements.reserve(Operand.Offset.Symbols.size());
  for (Value Symbol : Operand.Offset.Symbols) {
    if (Symbol == LoopIV) {
      SymbolReplacements.push_back(getAffineDimExpr(KAxis, Loc.getContext()));
      continue;
    }
    auto It = llvm::find(Symbols, Symbol);
    SymbolReplacements.push_back(getAffineSymbolExpr(
        std::distance(Symbols.begin(), It), Loc.getContext()));
  }

  AffineExpr Expr = Operand.Offset.Expr.replaceDimsAndSymbols(
      DimReplacements, SymbolReplacements);
  Expr = simplifyAffineExpr(Expr, OperandShape.size(), Symbols.size());

  Value Offset = emitAffineExpr(Builder, Loc, Expr, Symbols, OperandShape);
  if (!Offset)
    return {};

  tile::AddPtrOp OldPtr = addPtr(Operand.Load.getPtr());
  auto OldPtrTy = cast<RankedTensorType>(Operand.Load.getPtr().getType());
  Type PtrTy = RankedTensorType::get(OperandShape, OldPtrTy.getElementType());
  auto Ptr = Builder.create<tile::AddPtrOp>(Loc, PtrTy, OldPtr.getPtr(), Offset);

  auto OldValueTy = cast<RankedTensorType>(Operand.Load.getResult().getType());
  Type ValueTy =
      RankedTensorType::get(OperandShape, OldValueTy.getElementType());
  return Builder
      .create<tile::LoadOp>(Loc, ValueTy, Ptr.getResult(), Value(), Value(),
                            Operand.Load.getCache(), Operand.Load.getEvict(),
                            Operand.Load.getIsVolatile())
      .getResult();
}

class DotRecognizer {
public:
  explicit DotRecognizer(func::FuncOp Func) : Func(Func) {}

  bool run() {
    SmallVector<affine::AffineForOp, 8> Loops;
    Func.walk([&](affine::AffineForOp For) { Loops.push_back(For); });
    for (affine::AffineForOp For : llvm::reverse(Loops)) {
      if (For->getBlock())
        Changed |= tryRecognize(For);
    }
    return Changed;
  }

private:
  bool tryRecognize(affine::AffineForOp For) {
    if (For.getRegionIterArgs().size() != 1 || For.getNumResults() != 1 ||
        !For.hasConstantLowerBound() || !For.hasConstantUpperBound() ||
        For.getConstantLowerBound() != 0 || For.getStep() != 1)
      return false;

    auto Yield =
        dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
    if (!Yield || Yield.getNumOperands() != 1)
      return false;

    BlockArgument AccArg = For.getRegionIterArgs().front();
    std::optional<DotCombiner> Combiner =
        matchDotCombiner(Yield.getOperand(0), AccArg);
    if (!Combiner)
      return false;

    auto AccTy = dyn_cast<RankedTensorType>(For.getResult(0).getType());
    if (!AccTy || AccTy.getRank() != 2)
      return false;
    SmallVector<int64_t, 2> ResultShape(AccTy.getShape());

    std::optional<DotLoad> Lhs =
        matchDotLoad(Combiner->Lhs, For.getInductionVar(), ResultShape);
    if (!Lhs)
      Lhs = matchProjectedDotLoad(Combiner->Lhs, For.getInductionVar(),
                                  ResultShape);
    std::optional<DotLoad> Rhs =
        matchDotLoad(Combiner->Rhs, For.getInductionVar(), ResultShape);
    if (!Rhs)
      Rhs = matchProjectedDotLoad(Combiner->Rhs, For.getInductionVar(),
                                  ResultShape);
    if (!Lhs || !Rhs || Lhs->ResultAxis == Rhs->ResultAxis)
      return false;

    DotLoad *A = Lhs->ResultAxis == 0 ? &*Lhs : &*Rhs;
    DotLoad *B = Lhs->ResultAxis == 1 ? &*Lhs : &*Rhs;
    if (A->ResultAxis != 0 || B->ResultAxis != 1)
      return false;

    OpBuilder Builder(For);
    int64_t KExtent = For.getConstantUpperBound();
    Value DotA = buildDotOperand(Builder, For.getLoc(), *A,
                                 For.getInductionVar(), ResultShape,
                                 /*ResultAxis=*/0, /*NonKAxis=*/0,
                                 /*KAxis=*/1, KExtent);
    Value DotB = buildDotOperand(Builder, For.getLoc(), *B,
                                 For.getInductionVar(), ResultShape,
                                 /*ResultAxis=*/1, /*NonKAxis=*/1,
                                 /*KAxis=*/0, KExtent);
    if (!DotA || !DotB)
      return false;

    Value Dot =
        Builder
            .create<tile::DotOp>(For.getLoc(), AccTy, DotA, DotB,
                                 For.getInits().front(),
                                 tile::InputPrecision::IEEE, 0)
            .getResult();
    For.getResult(0).replaceAllUsesWith(Dot);
    For.erase();
    return true;
  }

  func::FuncOp Func;
  bool Changed = false;
};

class TileLiftRecognizeDotPass
    : public PassWrapper<TileLiftRecognizeDotPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftRecognizeDotPass)

  StringRef getArgument() const final { return "tilelift-recognize-dot"; }

  StringRef getDescription() const final {
    return "Recognize simple Tile IR dot-product loops.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, arith::ArithDialect,
                    func::FuncDialect, math::MathDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    for (func::FuncOp Func : getOperation().getOps<func::FuncOp>()) {
      if (!Func.isDeclaration())
        DotRecognizer(Func).run();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftRecognizeDotPass() {
  return std::make_unique<TileLiftRecognizeDotPass>();
}

} // namespace tile_lift
