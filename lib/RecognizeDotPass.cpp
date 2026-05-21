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
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <string>
#include <z3++.h>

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

static bool usesDim(AffineExpr Expr, unsigned Dim) {
  llvm::SmallBitVector Dims(Dim + 1);
  collectDims(Expr, Dims);
  return Dims.test(Dim);
}

static Value loadValue(Value Value) {
  if (auto Ext = Value.getDefiningOp<arith::ExtFOp>())
    return Ext.getIn();
  return Value;
}

static bool isLocalPointerBase(Value Base) {
  auto MakePtr = Base.getDefiningOp<tile::MakePtrOp>();
  return MakePtr && MakePtr->hasAttr("tile.alloca");
}

static Value pointerRootBase(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return pointerRootBase(Trans.getSrc());
  if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
    return pointerRootBase(Splat.getSrc());
  if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>())
    return pointerRootBase(AddPtr.getPtr());
  return Ptr;
}

static z3::expr z3Int(z3::context &Context, int64_t Value) {
  return Context.int_val(std::to_string(Value).c_str());
}

static void setZ3Timeout(z3::context &Context, z3::solver &Solver) {
  z3::params Params(Context);
  Params.set("timeout", 50u);
  Solver.set(Params);
}

static std::optional<z3::expr>
z3AffineExpr(z3::context &Context, AffineExpr Expr,
             ArrayRef<z3::expr> Dims, ArrayRef<Value> ImageSymbols,
             ArrayRef<Value> MergedSymbols, ArrayRef<z3::expr> Symbols) {
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
    if (Dim.getPosition() >= Dims.size())
      return std::nullopt;
    return Dims[Dim.getPosition()];
  }
  if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
    if (Symbol.getPosition() >= ImageSymbols.size())
      return std::nullopt;
    auto It = llvm::find(MergedSymbols, ImageSymbols[Symbol.getPosition()]);
    if (It == MergedSymbols.end())
      return std::nullopt;
    return Symbols[std::distance(MergedSymbols.begin(), It)];
  }
  if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
    return z3Int(Context, Constant.getValue());

  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return std::nullopt;

  std::optional<z3::expr> Lhs =
      z3AffineExpr(Context, Binary.getLHS(), Dims, ImageSymbols,
                   MergedSymbols, Symbols);
  std::optional<z3::expr> Rhs =
      z3AffineExpr(Context, Binary.getRHS(), Dims, ImageSymbols,
                   MergedSymbols, Symbols);
  if (!Lhs || !Rhs)
    return std::nullopt;

  switch (Binary.getKind()) {
  case AffineExprKind::Add:
    return *Lhs + *Rhs;
  case AffineExprKind::Mul:
    return *Lhs * *Rhs;
  case AffineExprKind::FloorDiv:
    return *Lhs / *Rhs;
  case AffineExprKind::Mod:
    return z3::mod(*Lhs, *Rhs);
  default:
    return std::nullopt;
  }
}

static void appendUnique(SmallVectorImpl<Value> &Values, ArrayRef<Value> New) {
  for (Value V : New)
    if (!llvm::is_contained(Values, V))
      Values.push_back(V);
}

static bool proveSameOffsetZ3(const PointerExprImage &Lhs,
                              const PointerExprImage &Rhs) {
  if (Lhs.Base != Rhs.Base || Lhs.Shape != Rhs.Shape)
    return false;
  if (Lhs.Symbols == Rhs.Symbols && Lhs.Expr == Rhs.Expr)
    return true;

  z3::context Context;
  SmallVector<z3::expr, 4> Dims;
  for (auto It : llvm::enumerate(Lhs.Shape))
    Dims.push_back(Context.int_const(("d" + std::to_string(It.index())).c_str()));

  SmallVector<Value, 8> Symbols;
  appendUnique(Symbols, Lhs.Symbols);
  appendUnique(Symbols, Rhs.Symbols);
  SmallVector<z3::expr, 8> SymbolExprs;
  for (auto It : llvm::enumerate(Symbols))
    SymbolExprs.push_back(
        Context.int_const(("s" + std::to_string(It.index())).c_str()));

  std::optional<z3::expr> LhsExpr =
      z3AffineExpr(Context, Lhs.Expr, Dims, Lhs.Symbols, Symbols, SymbolExprs);
  std::optional<z3::expr> RhsExpr =
      z3AffineExpr(Context, Rhs.Expr, Dims, Rhs.Symbols, Symbols, SymbolExprs);
  if (!LhsExpr || !RhsExpr)
    return false;

  z3::solver Solver(Context);
  setZ3Timeout(Context, Solver);
  for (auto It : llvm::enumerate(Lhs.Shape)) {
    int64_t Extent = It.value();
    if (Extent <= 0 || ShapedType::isDynamic(Extent))
      return false;
    Solver.add(Dims[It.index()] >= 0);
    Solver.add(Dims[It.index()] < z3Int(Context, Extent));
  }
  Solver.add(*LhsExpr != *RhsExpr);
  return Solver.check() == z3::unsat;
}

static int64_t floorDivSigned(int64_t Lhs, int64_t Rhs) {
  int64_t Quotient = Lhs / Rhs;
  int64_t Remainder = Lhs % Rhs;
  if (Remainder != 0 && ((Remainder > 0) != (Rhs > 0)))
    --Quotient;
  return Quotient;
}

static std::optional<int64_t> evalConstantAffineExpr(AffineExpr Expr) {
  if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
    return Constant.getValue();

  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return std::nullopt;

  std::optional<int64_t> Lhs = evalConstantAffineExpr(Binary.getLHS());
  std::optional<int64_t> Rhs = evalConstantAffineExpr(Binary.getRHS());
  if (!Lhs || !Rhs)
    return std::nullopt;

  switch (Binary.getKind()) {
  case AffineExprKind::Add:
    return *Lhs + *Rhs;
  case AffineExprKind::Mul:
    return *Lhs * *Rhs;
  case AffineExprKind::FloorDiv:
    if (*Rhs == 0)
      return std::nullopt;
    return floorDivSigned(*Lhs, *Rhs);
  case AffineExprKind::CeilDiv:
    if (*Rhs == 0)
      return std::nullopt;
    return -floorDivSigned(-*Lhs, *Rhs);
  case AffineExprKind::Mod:
    if (*Rhs == 0)
      return std::nullopt;
    return *Lhs - floorDivSigned(*Lhs, *Rhs) * *Rhs;
  default:
    return std::nullopt;
  }
}

static bool dependsOnSymbolZ3(const PointerExprImage &Image, Value Symbol) {
  auto SymbolIt = llvm::find(Image.Symbols, Symbol);
  if (SymbolIt == Image.Symbols.end())
    return false;
  unsigned SymbolPos = std::distance(Image.Symbols.begin(), SymbolIt);

  z3::context Context;
  SmallVector<z3::expr, 4> Dims0;
  SmallVector<z3::expr, 4> Dims1;
  for (auto It : llvm::enumerate(Image.Shape)) {
    Dims0.push_back(
        Context.int_const(("d" + std::to_string(It.index()) + "_0").c_str()));
    Dims1.push_back(
        Context.int_const(("d" + std::to_string(It.index()) + "_1").c_str()));
  }

  SmallVector<z3::expr, 8> Symbols0;
  SmallVector<z3::expr, 8> Symbols1;
  for (auto It : llvm::enumerate(Image.Symbols)) {
    Symbols0.push_back(
        Context.int_const(("s" + std::to_string(It.index()) + "_0").c_str()));
    Symbols1.push_back(
        Context.int_const(("s" + std::to_string(It.index()) + "_1").c_str()));
  }

  std::optional<z3::expr> Expr0 =
      z3AffineExpr(Context, Image.Expr, Dims0, Image.Symbols, Image.Symbols,
                   Symbols0);
  std::optional<z3::expr> Expr1 =
      z3AffineExpr(Context, Image.Expr, Dims1, Image.Symbols, Image.Symbols,
                   Symbols1);
  if (!Expr0 || !Expr1)
    return false;

  z3::solver Solver(Context);
  setZ3Timeout(Context, Solver);
  for (auto It : llvm::enumerate(Image.Shape)) {
    int64_t Extent = It.value();
    if (Extent <= 0 || ShapedType::isDynamic(Extent))
      return false;
    Solver.add(Dims0[It.index()] >= 0);
    Solver.add(Dims0[It.index()] < z3Int(Context, Extent));
    Solver.add(Dims1[It.index()] >= 0);
    Solver.add(Dims1[It.index()] < z3Int(Context, Extent));
    Solver.add(Dims0[It.index()] == Dims1[It.index()]);
  }

  for (auto It : llvm::enumerate(Image.Symbols)) {
    if (It.value() == Symbol)
      Solver.add(Symbols0[It.index()] != Symbols1[It.index()]);
    else
      Solver.add(Symbols0[It.index()] == Symbols1[It.index()]);
  }
  Solver.add(*Expr0 != *Expr1);
  z3::check_result Result = Solver.check();
  if (Result == z3::sat)
    return true;
  if (Result == z3::unsat)
    return false;
  return usesSymbol(Image.Expr, SymbolPos);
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

struct LocalOuterProductCandidate {
  tile::StoreOp Store;
  tile::LoadOp Lhs;
  tile::LoadOp Rhs;
  tile::LoadOp Acc;
  affine::AffineForOp ILoop;
  affine::AffineForOp JLoop;
  PointerExprImage LhsPtr;
  PointerExprImage RhsPtr;
  PointerExprImage AccPtr;
};

enum class LogicalTermKind { Dim, Symbol };

struct LogicalTerm {
  LogicalTermKind Kind;
  unsigned Dim = 0;
  Value Symbol;
  int64_t Extent = 1;
};

struct CollapsedDotPlan {
  affine::AffineForOp KLoop;
  SmallVector<LogicalTerm, 4> MTerms;
  SmallVector<LogicalTerm, 4> NTerms;
  SmallVector<LogicalTerm, 4> KTerms;
  int64_t MExtent = 1;
  int64_t NExtent = 1;
  int64_t KExtent = 1;
};

struct LocalOuterProductCombiner {
  tile::LoadOp Lhs;
  tile::LoadOp Rhs;
  tile::LoadOp Acc;
};

static bool hasCompatibleTileMemoryAccess(tile::LoadOp Load, Value Mask) {
  return Load && Load.getMask() == Mask && !Load.getOther();
}

static std::optional<LocalOuterProductCombiner>
matchLocalOuterProductCombiner(Value StoredValue, Value Mask) {
  if (auto Fma = StoredValue.getDefiningOp<math::FmaOp>()) {
    auto Lhs = loadValue(Fma.getA()).getDefiningOp<tile::LoadOp>();
    auto Rhs = loadValue(Fma.getB()).getDefiningOp<tile::LoadOp>();
    auto Acc = loadValue(Fma.getC()).getDefiningOp<tile::LoadOp>();
    if (!hasCompatibleTileMemoryAccess(Lhs, Mask) ||
        !hasCompatibleTileMemoryAccess(Rhs, Mask) ||
        !hasCompatibleTileMemoryAccess(Acc, Mask))
      return std::nullopt;
    return LocalOuterProductCombiner{Lhs, Rhs, Acc};
  }

  auto Add = StoredValue.getDefiningOp<arith::AddFOp>();
  if (!Add)
    return std::nullopt;

  Value MulValue;
  auto Acc = loadValue(Add.getLhs()).getDefiningOp<tile::LoadOp>();
  if (hasCompatibleTileMemoryAccess(Acc, Mask)) {
    MulValue = Add.getRhs();
  } else {
    Acc = loadValue(Add.getRhs()).getDefiningOp<tile::LoadOp>();
    if (!hasCompatibleTileMemoryAccess(Acc, Mask))
      return std::nullopt;
    MulValue = Add.getLhs();
  }

  auto Mul = MulValue.getDefiningOp<arith::MulFOp>();
  if (!Mul)
    return std::nullopt;

  auto Lhs = loadValue(Mul.getLhs()).getDefiningOp<tile::LoadOp>();
  auto Rhs = loadValue(Mul.getRhs()).getDefiningOp<tile::LoadOp>();
  if (!hasCompatibleTileMemoryAccess(Lhs, Mask) ||
      !hasCompatibleTileMemoryAccess(Rhs, Mask))
    return std::nullopt;
  return LocalOuterProductCombiner{Lhs, Rhs, Acc};
}

static std::optional<LocalOuterProductCandidate>
matchLocalOuterProductCandidate(tile::StoreOp Store) {
  std::optional<LocalOuterProductCombiner> Combiner =
      matchLocalOuterProductCombiner(Store.getValue(), Store.getMask());
  if (!Combiner)
    return std::nullopt;
  return LocalOuterProductCandidate{Store, Combiner->Lhs, Combiner->Rhs,
                                    Combiner->Acc,
                                    affine::AffineForOp(),
                                    affine::AffineForOp(),
                                    PointerExprImage(), PointerExprImage(),
                                    PointerExprImage()};
}

struct SymbolicExpr;
using SymbolicExprRef = std::shared_ptr<SymbolicExpr>;

struct SymbolicExpr {
  enum class Kind { Unknown, Load, Add, Mul, Fma, Cast, Constant };

  Kind K;
  std::string Label;
  Value LoadBase;
  bool LoadIsLocal = false;
  SmallVector<SymbolicExprRef, 3> Operands;
};

struct SymbolicProduct {
  SymbolicExprRef Lhs;
  SymbolicExprRef Rhs;
};

struct SymbolicAccumulation {
  SymbolicExprRef Base;
  SmallVector<SymbolicProduct, 8> Terms;
};

struct SymbolicLoadSource {
  std::string Key;
  Value Base;
  bool IsLocal = false;
};

static SymbolicExprRef makeSymbolicExpr(SymbolicExpr::Kind K,
                                        std::string Label = {}) {
  return std::make_shared<SymbolicExpr>(
      SymbolicExpr{K, std::move(Label), Value(), false,
                   SmallVector<SymbolicExprRef, 3>()});
}

static SymbolicExprRef makeSymbolicExpr(SymbolicExpr::Kind K,
                                        ArrayRef<SymbolicExprRef> Operands,
                                        std::string Label = {}) {
  auto Expr = makeSymbolicExpr(K, std::move(Label));
  llvm::append_range(Expr->Operands, Operands);
  return Expr;
}

static SymbolicExprRef stripSymbolicCast(SymbolicExprRef Expr) {
  while (Expr && Expr->K == SymbolicExpr::Kind::Cast &&
         Expr->Operands.size() == 1)
    Expr = Expr->Operands.front();
  return Expr;
}

static std::optional<SymbolicProduct> symbolicProduct(SymbolicExprRef Expr) {
  Expr = stripSymbolicCast(Expr);
  if (!Expr || Expr->K != SymbolicExpr::Kind::Mul ||
      Expr->Operands.size() != 2)
    return std::nullopt;
  return SymbolicProduct{stripSymbolicCast(Expr->Operands[0]),
                         stripSymbolicCast(Expr->Operands[1])};
}

static bool collectSymbolicAccumulation(SymbolicExprRef Expr,
                                        SymbolicAccumulation &Accum) {
  Expr = stripSymbolicCast(Expr);
  if (!Expr)
    return false;

  if (Expr->K == SymbolicExpr::Kind::Fma && Expr->Operands.size() == 3) {
    if (!collectSymbolicAccumulation(Expr->Operands[2], Accum))
      return false;
    Accum.Terms.push_back(
        SymbolicProduct{stripSymbolicCast(Expr->Operands[0]),
                        stripSymbolicCast(Expr->Operands[1])});
    return true;
  }

  if (Expr->K == SymbolicExpr::Kind::Add && Expr->Operands.size() == 2) {
    if (std::optional<SymbolicProduct> Product =
            symbolicProduct(Expr->Operands[0])) {
      if (!collectSymbolicAccumulation(Expr->Operands[1], Accum))
        return false;
      Accum.Terms.push_back(*Product);
      return true;
    }
    if (std::optional<SymbolicProduct> Product =
            symbolicProduct(Expr->Operands[1])) {
      if (!collectSymbolicAccumulation(Expr->Operands[0], Accum))
        return false;
      Accum.Terms.push_back(*Product);
      return true;
    }
  }

  if (Accum.Base)
    return false;
  Accum.Base = Expr;
  return true;
}

static bool isSymbolicLoad(SymbolicExprRef Expr) {
  Expr = stripSymbolicCast(Expr);
  return Expr && Expr->K == SymbolicExpr::Kind::Load;
}

static bool isLocalSymbolicLoad(SymbolicExprRef Expr) {
  Expr = stripSymbolicCast(Expr);
  return Expr && Expr->K == SymbolicExpr::Kind::Load && Expr->LoadIsLocal;
}

static bool isGlobalSymbolicLoad(SymbolicExprRef Expr) {
  Expr = stripSymbolicCast(Expr);
  return Expr && Expr->K == SymbolicExpr::Kind::Load && !Expr->LoadIsLocal;
}

static std::optional<SymbolicLoadSource>
symbolicLoadSource(SymbolicExprRef Expr) {
  Expr = stripSymbolicCast(Expr);
  if (!Expr || Expr->K != SymbolicExpr::Kind::Load)
    return std::nullopt;
  return SymbolicLoadSource{Expr->Label, Expr->LoadBase, Expr->LoadIsLocal};
}

static SmallVector<int64_t, 4> symbolicValueShape(Value V) {
  auto Ty = dyn_cast<RankedTensorType>(V.getType());
  if (!Ty)
    return {};
  return SmallVector<int64_t, 4>(Ty.getShape());
}

static int64_t symbolicNumElements(ArrayRef<int64_t> Shape) {
  int64_t NumElements = 1;
  for (int64_t Dim : Shape) {
    if (Dim < 0 || ShapedType::isDynamic(Dim))
      return -1;
    NumElements *= Dim;
  }
  return NumElements;
}

class BoundedSymbolicExecutor {
public:
  struct StoreTrace {
    Value Base;
    bool IsLocal = false;
    bool PointerAnalyzed = true;
    SymbolicExprRef Expr;
  };

  bool execute(Operation &Root) {
    if (auto For = dyn_cast<affine::AffineForOp>(Root))
      executeFor(For);
    else if (Root.getBlock())
      executeBlock(*Root.getBlock(), /*Only=*/&Root);
    return !Failed;
  }

  bool execute(func::FuncOp Func) {
    if (Func.empty()) {
      Failed = true;
      return false;
    }
    executeBlock(Func.getBody().front());
    return !Failed;
  }

  unsigned getNumStores() const { return NumStores; }
  unsigned getForwardedLoads() const { return ForwardedLoads; }
  ArrayRef<StoreTrace> getStoreTraces() const { return StoreTraces; }

private:
  struct MemoryCell {
    Value Base;
    bool IsLocal = false;
    PointerExprImage Image;
    bool Analyzed = true;
  };

  struct TensorWrite {
    MemoryCell Cell;
    Value StoredValue;
    SmallVector<int64_t, 4> Shape;
    unsigned Version = 0;
  };

  using YieldedValues = SmallVector<SymbolicExprRef, 4>;

  bool isProtectedSymbol(Value V) const {
    if (!V)
      return false;
    if (isa<BlockArgument>(V))
      return true;
    return V.getDefiningOp<tile::GetProgramIdOp>() ||
           V.getDefiningOp<tile::GetNumProgramsOp>();
  }

  bool dependsOnProtectedValue(Value V,
                               SmallPtrSetImpl<Value> &Visited) const {
    if (!V || !Visited.insert(V).second)
      return false;
    if (isProtectedSymbol(V))
      return true;
    Operation *Def = V.getDefiningOp();
    if (!Def)
      return false;
    for (Value Operand : Def->getOperands())
      if (dependsOnProtectedValue(Operand, Visited))
        return true;
    return false;
  }

  bool dependsOnProtectedValue(Value V) const {
    SmallPtrSet<Value, 16> Visited;
    return dependsOnProtectedValue(V, Visited);
  }

  bool loopIsBlockLocalFinite(affine::AffineForOp For) const {
    if (!For.hasConstantLowerBound() || !For.hasConstantUpperBound() ||
        For.getStep() <= 0)
      return false;
    for (Value Operand : For.getLowerBoundOperands())
      if (dependsOnProtectedValue(Operand))
        return false;
    for (Value Operand : For.getUpperBoundOperands())
      if (dependsOnProtectedValue(Operand))
        return false;
    return true;
  }

  void enumerateIndices(ArrayRef<int64_t> Shape,
                        llvm::function_ref<void(ArrayRef<int64_t>)> Fn) {
    SmallVector<int64_t, 4> Indices(Shape.size(), 0);
    enumerateIndicesRec(Shape, Indices, 0, Fn);
  }

  void enumerateIndicesRec(ArrayRef<int64_t> Shape,
                           SmallVectorImpl<int64_t> &Indices, unsigned Dim,
                           llvm::function_ref<void(ArrayRef<int64_t>)> Fn) {
    if (Dim == Shape.size()) {
      Fn(Indices);
      return;
    }
    int64_t Extent = Shape[Dim];
    if (Extent < 0 || ShapedType::isDynamic(Extent)) {
      Failed = true;
      return;
    }
    for (int64_t I = 0; I < Extent; ++I) {
      Indices[Dim] = I;
      enumerateIndicesRec(Shape, Indices, Dim + 1, Fn);
      if (Failed)
        return;
    }
  }

  MemoryCell pointerCell(Value Ptr, ArrayRef<int64_t> Indices = {}) {
    FailureOr<PointerExprImage> Image = analyzePointerExpr(Ptr);
    if (failed(Image)) {
      Value Root = pointerRootBase(Ptr);
      MLIRContext *Context = Ptr.getContext();
      PointerExprImage Uninterpreted{
          Root, getAffineSymbolExpr(0, Context), {}, {Ptr}};
      return MemoryCell{Root, isLocalPointerBase(Root),
                        std::move(Uninterpreted), false};
    }

    MLIRContext *Context = Ptr.getContext();
    if (!Indices.empty() && Indices.size() != Image->Shape.size()) {
      Failed = true;
      return {};
    }

    SmallVector<AffineExpr, 8> DimReplacements;
    for (int64_t Index : Indices)
      DimReplacements.push_back(getAffineConstantExpr(Index, Context));

    SmallVector<AffineExpr, 8> SymbolReplacements;
    SmallVector<Value, 8> RemainingSymbolValues;
    unsigned RemainingSymbols = 0;
    for (Value Symbol : Image->Symbols) {
      auto It = ScalarValues.find(Symbol);
      if (It != ScalarValues.end()) {
        SymbolReplacements.push_back(
            getAffineConstantExpr(It->second, Context));
        continue;
      }
      RemainingSymbolValues.push_back(Symbol);
      SymbolReplacements.push_back(
          getAffineSymbolExpr(RemainingSymbols++, Context));
    }

    AffineExpr Expr;
    unsigned NumDims = 0;
    SmallVector<int64_t, 4> Shape;
    if (Indices.empty()) {
      Expr = Image->Expr.replaceSymbols(SymbolReplacements);
      NumDims = Image->Shape.size();
      Shape.assign(Image->Shape.begin(), Image->Shape.end());
    } else {
      Expr = Image->Expr.replaceDimsAndSymbols(DimReplacements,
                                               SymbolReplacements);
    }
    Expr = simplifyAffineExpr(Expr, NumDims, RemainingSymbols);
    PointerExprImage CellImage{Image->Base, Expr, Shape,
                               std::move(RemainingSymbolValues)};
    return MemoryCell{Image->Base, isLocalPointerBase(Image->Base),
                      std::move(CellImage), true};
  }

  SymbolicExprRef loadLeaf(const MemoryCell &Cell) {
    std::string Label;
    llvm::raw_string_ostream OS(Label);
    OS << reinterpret_cast<uintptr_t>(Cell.Base.getAsOpaquePointer()) << ":";
    Cell.Image.Expr.print(OS);
    SymbolicExprRef Expr =
        makeSymbolicExpr(SymbolicExpr::Kind::Load, OS.str());
    Expr->LoadBase = Cell.Base;
    Expr->LoadIsLocal = Cell.IsLocal;
    return Expr;
  }

  SymbolicExprRef lookupMemory(const MemoryCell &Cell) {
    for (const TensorWrite &Write : llvm::reverse(TensorWrites)) {
      if (LookupLimit && Write.Version >= *LookupLimit)
        continue;
      if (Write.Cell.Base != Cell.Base)
        continue;
      if (!Write.Cell.Analyzed || !Cell.Analyzed)
        continue;
      if (SymbolicExprRef Forwarded = forwardTensorWrite(Write, Cell)) {
        ++ForwardedLoads;
        return Forwarded;
      }
    }
    return {};
  }

  SymbolicExprRef forwardTensorWrite(const TensorWrite &Write,
                                     const MemoryCell &Load) {
    std::optional<int64_t> LoadConstantOffset;
    if (Load.Image.Shape.empty() && Load.Image.Symbols.empty())
      LoadConstantOffset = evalConstantAffineExpr(Load.Image.Expr);

    if (Write.Shape.empty()) {
      if (proveSameOffsetZ3(Write.Cell.Image, Load.Image))
        return evalAtWriteTime(Write.StoredValue, Write.Version);
      return {};
    }

    SymbolicExprRef Result;
    enumerateIndices(Write.Shape, [&](ArrayRef<int64_t> Indices) {
      if (Result || Failed)
        return;
      MemoryCell StoreCell = scalarCell(Write.Cell, Indices);
      if (Failed)
        return;
      if (LoadConstantOffset && StoreCell.Image.Shape.empty() &&
          StoreCell.Image.Symbols.empty()) {
        std::optional<int64_t> StoreConstantOffset =
            evalConstantAffineExpr(StoreCell.Image.Expr);
        if (!StoreConstantOffset || *StoreConstantOffset != *LoadConstantOffset)
          return;
      }
      if (proveSameOffsetZ3(StoreCell.Image, Load.Image))
        Result = evalElementAtWriteTime(Write.StoredValue, Indices,
                                        Write.Version);
    });
    return Result;
  }

  SymbolicExprRef evalAtWriteTime(Value V, unsigned Version) {
    std::optional<unsigned> OldLimit = LookupLimit;
    LookupLimit = Version;
    SymbolicExprRef Result = eval(V);
    LookupLimit = OldLimit;
    return Result;
  }

  SymbolicExprRef evalElementAtWriteTime(Value V, ArrayRef<int64_t> Indices,
                                         unsigned Version) {
    std::optional<unsigned> OldLimit = LookupLimit;
    LookupLimit = Version;
    SymbolicExprRef Result = evalElement(V, Indices);
    LookupLimit = OldLimit;
    return Result;
  }

  MemoryCell scalarCell(const MemoryCell &Cell, ArrayRef<int64_t> Indices) {
    if (Indices.empty())
      return Cell;
    if (!Cell.Analyzed)
      return Cell;
    if (Indices.size() != Cell.Image.Shape.size()) {
      Failed = true;
      return {};
    }
    MLIRContext *Context = Cell.Image.Expr.getContext();
    SmallVector<AffineExpr, 8> DimReplacements;
    for (int64_t Index : Indices)
      DimReplacements.push_back(getAffineConstantExpr(Index, Context));
    AffineExpr Expr = Cell.Image.Expr.replaceDims(DimReplacements);
    Expr = simplifyAffineExpr(Expr, 0, Cell.Image.Symbols.size());
    PointerExprImage Image{Cell.Image.Base, Expr, {}, Cell.Image.Symbols};
    return MemoryCell{Cell.Base, Cell.IsLocal, std::move(Image)};
  }

  SymbolicExprRef unknown(Value V) {
    std::string Label;
    llvm::raw_string_ostream OS(Label);
    OS << reinterpret_cast<uintptr_t>(V.getAsOpaquePointer());
    return makeSymbolicExpr(SymbolicExpr::Kind::Unknown, OS.str());
  }

  SymbolicExprRef evalElement(Value V, ArrayRef<int64_t> Indices) {
    Operation *Def = V.getDefiningOp();
    if (!Def)
      return unknown(V);

    SmallVector<int64_t, 4> Shape = symbolicValueShape(V);
    if (Shape.empty() && !Indices.empty())
      return eval(V);

    if (!Shape.empty() && Shape.size() != Indices.size()) {
      Failed = true;
      return unknown(V);
    }

    if (auto Load = dyn_cast<tile::LoadOp>(Def)) {
      MemoryCell Cell = pointerCell(Load.getPtr(), Indices);
      if (Failed)
        return unknown(V);
      if (SymbolicExprRef Forwarded = lookupMemory(Cell))
        return Forwarded;
      return loadLeaf(Cell);
    }

    if (auto Dot = dyn_cast<tile::DotOp>(Def))
      return evalDotElement(Dot, Indices);

    if (auto Fma = dyn_cast<math::FmaOp>(Def))
      return makeSymbolicExpr(
          SymbolicExpr::Kind::Fma,
          SmallVector<SymbolicExprRef, 3>{evalElement(Fma.getA(), Indices),
                                          evalElement(Fma.getB(), Indices),
                                          evalElement(Fma.getC(), Indices)});

    if (auto Add = dyn_cast<arith::AddFOp>(Def))
      return makeSymbolicExpr(
          SymbolicExpr::Kind::Add,
          SmallVector<SymbolicExprRef, 2>{evalElement(Add.getLhs(), Indices),
                                          evalElement(Add.getRhs(), Indices)});

    if (auto Mul = dyn_cast<arith::MulFOp>(Def))
      return makeSymbolicExpr(
          SymbolicExpr::Kind::Mul,
          SmallVector<SymbolicExprRef, 2>{evalElement(Mul.getLhs(), Indices),
                                          evalElement(Mul.getRhs(), Indices)});

    if (auto Ext = dyn_cast<arith::ExtFOp>(Def))
      return makeSymbolicExpr(
          SymbolicExpr::Kind::Cast,
          SmallVector<SymbolicExprRef, 1>{evalElement(Ext.getIn(), Indices)});

    if (auto Trunc = dyn_cast<arith::TruncFOp>(Def))
      return makeSymbolicExpr(
          SymbolicExpr::Kind::Cast,
          SmallVector<SymbolicExprRef, 1>{evalElement(Trunc.getIn(), Indices)});

    if (auto Splat = dyn_cast<tile::SplatOp>(Def))
      return eval(Splat.getSrc());

    return eval(V);
  }

  SymbolicExprRef evalDotElement(tile::DotOp Dot, ArrayRef<int64_t> Indices) {
    auto AccTy = dyn_cast<RankedTensorType>(Dot.getC().getType());
    auto ATy = dyn_cast<RankedTensorType>(Dot.getA().getType());
    auto BTy = dyn_cast<RankedTensorType>(Dot.getB().getType());
    if (!AccTy || !ATy || !BTy) {
      Failed = true;
      return unknown(Dot.getResult());
    }

    if (AccTy.getRank() == 2 && ATy.getRank() == 2 && BTy.getRank() == 2 &&
        Indices.size() == 2 &&
        ATy.getDimSize(0) == AccTy.getDimSize(0) &&
        BTy.getDimSize(1) == AccTy.getDimSize(1) &&
        ATy.getDimSize(1) == BTy.getDimSize(0)) {
      int64_t KExtent = ATy.getDimSize(1);
      if (KExtent <= 0 || ShapedType::isDynamic(KExtent)) {
        Failed = true;
        return unknown(Dot.getResult());
      }

      SymbolicExprRef Acc = evalElement(Dot.getC(), Indices);
      for (int64_t K = 0; K < KExtent; ++K) {
        SymbolicExprRef A = evalElement(Dot.getA(), {Indices[0], K});
        SymbolicExprRef B = evalElement(Dot.getB(), {K, Indices[1]});
        Acc = makeSymbolicExpr(SymbolicExpr::Kind::Fma,
                               SmallVector<SymbolicExprRef, 3>{A, B, Acc});
      }
      return Acc;
    }

    if (AccTy.getRank() == 4 && ATy.getRank() == 4 && BTy.getRank() == 4 &&
        Indices.size() == 4 &&
        ATy.getDimSize(0) == AccTy.getDimSize(0) &&
        ATy.getDimSize(1) == AccTy.getDimSize(1) &&
        ATy.getDimSize(2) == AccTy.getDimSize(2) &&
        BTy.getDimSize(0) == AccTy.getDimSize(0) &&
        BTy.getDimSize(1) == AccTy.getDimSize(1) &&
        BTy.getDimSize(3) == AccTy.getDimSize(3) &&
        ATy.getDimSize(3) == BTy.getDimSize(2)) {
      int64_t KExtent = ATy.getDimSize(3);
      if (KExtent <= 0 || ShapedType::isDynamic(KExtent)) {
        Failed = true;
        return unknown(Dot.getResult());
      }

      SymbolicExprRef Acc = evalElement(Dot.getC(), Indices);
      for (int64_t K = 0; K < KExtent; ++K) {
        SymbolicExprRef A =
            evalElement(Dot.getA(), {Indices[0], Indices[1], Indices[2], K});
        SymbolicExprRef B =
            evalElement(Dot.getB(), {Indices[0], Indices[1], K, Indices[3]});
        Acc = makeSymbolicExpr(SymbolicExpr::Kind::Fma,
                               SmallVector<SymbolicExprRef, 3>{A, B, Acc});
      }
      return Acc;
    }

    Failed = true;
    return unknown(Dot.getResult());
  }

  SymbolicExprRef eval(Value V) {
    auto It = Values.find(V);
    if (It != Values.end())
      return It->second;

    Operation *Def = V.getDefiningOp();
    if (!Def)
      return Values[V] = unknown(V);

    if (auto Load = dyn_cast<tile::LoadOp>(Def)) {
      MemoryCell Cell = pointerCell(Load.getPtr());
      if (Failed)
        return Values[V] = unknown(V);
      if (SymbolicExprRef Forwarded = lookupMemory(Cell))
        return Values[V] = Forwarded;
      return Values[V] = loadLeaf(Cell);
    }

    if (auto Fma = dyn_cast<math::FmaOp>(Def))
      return Values[V] = makeSymbolicExpr(
                 SymbolicExpr::Kind::Fma,
                 SmallVector<SymbolicExprRef, 3>{eval(Fma.getA()),
                                                 eval(Fma.getB()),
                                                 eval(Fma.getC())});

    if (auto Add = dyn_cast<arith::AddFOp>(Def))
      return Values[V] = makeSymbolicExpr(
                 SymbolicExpr::Kind::Add,
                 SmallVector<SymbolicExprRef, 2>{eval(Add.getLhs()),
                                                 eval(Add.getRhs())});

    if (auto Mul = dyn_cast<arith::MulFOp>(Def))
      return Values[V] = makeSymbolicExpr(
                 SymbolicExpr::Kind::Mul,
                 SmallVector<SymbolicExprRef, 2>{eval(Mul.getLhs()),
                                                 eval(Mul.getRhs())});

    if (auto Ext = dyn_cast<arith::ExtFOp>(Def))
      return Values[V] = makeSymbolicExpr(
                 SymbolicExpr::Kind::Cast,
                 SmallVector<SymbolicExprRef, 1>{eval(Ext.getIn())});

    if (auto Trunc = dyn_cast<arith::TruncFOp>(Def))
      return Values[V] = makeSymbolicExpr(
                 SymbolicExpr::Kind::Cast,
                 SmallVector<SymbolicExprRef, 1>{eval(Trunc.getIn())});

    if (auto Splat = dyn_cast<tile::SplatOp>(Def))
      return Values[V] = eval(Splat.getSrc());

    if (auto Constant = dyn_cast<arith::ConstantOp>(Def)) {
      std::string Label;
      llvm::raw_string_ostream OS(Label);
      Constant.getValue().print(OS);
      return Values[V] =
                 makeSymbolicExpr(SymbolicExpr::Kind::Constant, OS.str());
    }

    return Values[V] = unknown(V);
  }

  YieldedValues executeBlock(Block &Block, Operation *Only = nullptr) {
    for (Operation &Op : Block) {
      if (Only && &Op != Only)
        continue;
      if (auto Yield = dyn_cast<affine::AffineYieldOp>(Op)) {
        YieldedValues Values;
        for (Value Operand : Yield.getOperands())
          Values.push_back(eval(Operand));
        return Values;
      }
      executeOp(Op);
    }
    return {};
  }

  void executeOp(Operation &Op) {
    if (Failed)
      return;

    if (auto For = dyn_cast<affine::AffineForOp>(Op)) {
      executeFor(For);
      return;
    }

    if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
      SmallVector<int64_t, 4> Shape = symbolicValueShape(Store.getValue());
      int64_t NumElements = symbolicNumElements(Shape);
      if (NumElements < 0) {
        Failed = true;
        return;
      }
      MemoryCell Cell = pointerCell(Store.getPtr());
      if (Failed)
        return;
      TensorWrites.push_back(
          TensorWrite{Cell, Store.getValue(), Shape, NextWriteVersion++});
      SymbolicExprRef Value = Shape.empty()
                                  ? eval(Store.getValue())
                                  : evalElement(Store.getValue(),
                                                SmallVector<int64_t, 4>(
                                                    Shape.size(), 0));
      StoreTraces.push_back(
          StoreTrace{Cell.Base, Cell.IsLocal, Cell.Analyzed, Value});
      TensorWrites.push_back(TensorWrite{Cell, Store.getValue(), Shape});
      ++NumStores;
      return;
    }

    // Pure SSA results are evaluated lazily from the store/yield that consumes
    // them. Eager evaluation would incorrectly collapse tensor loads before
    // the scalar lane index is known.
  }

  void executeFor(affine::AffineForOp For) {
    SmallVector<SymbolicExprRef, 4> Carried;
    for (Value Init : For.getInits())
      Carried.push_back(eval(Init));

    if (!loopIsBlockLocalFinite(For)) {
      executeSymbolicForOnce(For, Carried);
      return;
    }

    auto OldScalarIt = ScalarValues.find(For.getInductionVar());
    bool HadOldScalar = OldScalarIt != ScalarValues.end();
    int64_t OldScalar = HadOldScalar ? OldScalarIt->second : 0;

    for (int64_t I = For.getConstantLowerBound();
         I < For.getConstantUpperBound(); I += For.getStep()) {
      forgetBlockResults(*For.getBody());
      ScalarValues[For.getInductionVar()] = I;
      for (auto It : llvm::enumerate(For.getRegionIterArgs()))
        Values[It.value()] = Carried[It.index()];

      YieldedValues Yielded = executeBlock(*For.getBody());
      if (!Yielded.empty()) {
        if (Yielded.size() != Carried.size()) {
          Failed = true;
          break;
        }
        Carried.assign(Yielded.begin(), Yielded.end());
      }
    }

    if (HadOldScalar)
      ScalarValues[For.getInductionVar()] = OldScalar;
    else
      ScalarValues.erase(For.getInductionVar());

    for (auto It : llvm::enumerate(For.getResults()))
      if (It.index() < Carried.size())
        Values[It.value()] = Carried[It.index()];
  }

  void executeSymbolicForOnce(affine::AffineForOp For,
                              SmallVectorImpl<SymbolicExprRef> &Carried) {
    forgetBlockResults(*For.getBody());
    for (auto It : llvm::enumerate(For.getRegionIterArgs()))
      Values[It.value()] = Carried[It.index()];

    YieldedValues Yielded = executeBlock(*For.getBody());
    if (!Yielded.empty()) {
      if (Yielded.size() != Carried.size()) {
        Failed = true;
        return;
      }
      Carried.assign(Yielded.begin(), Yielded.end());
    }

    for (auto It : llvm::enumerate(For.getResults()))
      if (It.index() < Carried.size())
        Values[It.value()] = Carried[It.index()];
  }

  void forgetBlockResults(Block &Block) {
    Block.walk([&](Operation *Op) {
      for (Value Result : Op->getResults())
        Values.erase(Result);
    });
  }

  DenseMap<Value, SymbolicExprRef> Values;
  DenseMap<Value, int64_t> ScalarValues;
  SmallVector<TensorWrite, 64> TensorWrites;
  SmallVector<StoreTrace, 32> StoreTraces;
  unsigned NumStores = 0;
  unsigned ForwardedLoads = 0;
  unsigned NextWriteVersion = 0;
  std::optional<unsigned> LookupLimit;
  bool Failed = false;
};

static bool
isAccumulationStoreTrace(const BoundedSymbolicExecutor::StoreTrace &Trace);

static bool provesSymbolicAccumulation(Operation &Root) {
  BoundedSymbolicExecutor Executor;
  if (!Executor.execute(Root) || Executor.getNumStores() == 0)
    return false;

  for (const BoundedSymbolicExecutor::StoreTrace &Trace :
       Executor.getStoreTraces()) {
    if (isAccumulationStoreTrace(Trace))
      return true;
  }

  return false;
}

static bool isAccumulationStoreTrace(
    const BoundedSymbolicExecutor::StoreTrace &Trace) {
  SymbolicAccumulation Accum;
  if (!collectSymbolicAccumulation(Trace.Expr, Accum))
    return false;
  if (!Accum.Base || Accum.Terms.empty())
    return false;
  SymbolicExprRef Base = stripSymbolicCast(Accum.Base);
  if (!Base)
    return false;
  if (Base->K == SymbolicExpr::Kind::Load) {
    if (Trace.IsLocal)
      return false;
  } else if (Base->K != SymbolicExpr::Kind::Constant) {
    return false;
  }

  for (const SymbolicProduct &Term : Accum.Terms) {
    std::optional<SymbolicLoadSource> Lhs = symbolicLoadSource(Term.Lhs);
    std::optional<SymbolicLoadSource> Rhs = symbolicLoadSource(Term.Rhs);
    if (!Lhs || !Rhs || !Lhs->Base || !Rhs->Base || Lhs->Base == Rhs->Base)
      return false;
  }
  return true;
}

static bool provesGlobalStoreAccumulation(func::FuncOp BlockFunc) {
  BoundedSymbolicExecutor Executor;
  if (!Executor.execute(BlockFunc) || Executor.getNumStores() == 0)
    return false;

  for (const BoundedSymbolicExecutor::StoreTrace &Trace :
       Executor.getStoreTraces()) {
    if (Trace.IsLocal)
      continue;
    if (!Trace.PointerAnalyzed)
      continue;
    if (isAccumulationStoreTrace(Trace))
      return true;
  }
  return false;
}

class Z3LocalDotAnalyzer {
public:
  explicit Z3LocalDotAnalyzer(func::FuncOp Func) : Func(Func) {}

  bool run() {
    bool Changed = false;
    SmallVector<affine::AffineForOp, 8> Loops;
    Func.walk([&](affine::AffineForOp For) { Loops.push_back(For); });
    for (affine::AffineForOp For : llvm::reverse(Loops)) {
      if (For->getBlock() && tryRecognizeLoop(For))
        Changed = true;
    }

    SmallVector<tile::StoreOp, 16> Stores;
    Func.walk([&](tile::StoreOp Store) {
      Stores.push_back(Store);
    });
    for (tile::StoreOp Store : Stores) {
      FailureOr<LocalOuterProductCandidate> Candidate = analyze(Store);
      if (succeeded(Candidate)) {
        rewrite(*Candidate);
        Changed = true;
      }
    }
    if (Func->hasAttr("tile.extracted_block") &&
        tryRewriteCanonicalSlicedGemm(Func))
      Changed = true;
    return Changed;
  }

private:
  tile::DotOp findRank2Dot(func::FuncOp Func) {
    tile::DotOp Result;
    Func.walk([&](tile::DotOp Dot) {
      auto ATy = dyn_cast<RankedTensorType>(Dot.getA().getType());
      auto BTy = dyn_cast<RankedTensorType>(Dot.getB().getType());
      auto CTy = dyn_cast<RankedTensorType>(Dot.getC().getType());
      if (!ATy || !BTy || !CTy || ATy.getRank() != 2 ||
          BTy.getRank() != 2 || CTy.getRank() != 2)
        return;
      if (ATy.getDimSize(0) == CTy.getDimSize(0) &&
          BTy.getDimSize(1) == CTy.getDimSize(1) &&
          ATy.getDimSize(1) == BTy.getDimSize(0))
        Result = Dot;
    });
    return Result;
  }

  struct CanonicalDotShape {
    tile::DotOp Dot;
    int64_t BM = 0;
    int64_t BN = 0;
    int64_t BK = 0;
  };

  std::optional<CanonicalDotShape> findCanonicalDotShape(func::FuncOp Func) {
    std::optional<CanonicalDotShape> Result;
    Func.walk([&](tile::DotOp Dot) {
      if (Result)
        return;
      auto ATy = dyn_cast<RankedTensorType>(Dot.getA().getType());
      auto BTy = dyn_cast<RankedTensorType>(Dot.getB().getType());
      auto CTy = dyn_cast<RankedTensorType>(Dot.getC().getType());
      if (!ATy || !BTy || !CTy)
        return;
      if (ATy.getRank() == 2 && BTy.getRank() == 2 && CTy.getRank() == 2 &&
          ATy.getDimSize(0) == CTy.getDimSize(0) &&
          BTy.getDimSize(1) == CTy.getDimSize(1) &&
          ATy.getDimSize(1) == BTy.getDimSize(0)) {
        Result = CanonicalDotShape{Dot, ATy.getDimSize(0), CTy.getDimSize(1),
                                   ATy.getDimSize(1)};
        return;
      }
      if (ATy.getRank() == 4 && BTy.getRank() == 4 && CTy.getRank() == 4 &&
          ATy.getDimSize(0) == CTy.getDimSize(0) &&
          ATy.getDimSize(1) == CTy.getDimSize(1) &&
          ATy.getDimSize(2) == CTy.getDimSize(2) &&
          BTy.getDimSize(0) == CTy.getDimSize(0) &&
          BTy.getDimSize(1) == CTy.getDimSize(1) &&
          BTy.getDimSize(3) == CTy.getDimSize(3) &&
          ATy.getDimSize(3) == BTy.getDimSize(2)) {
        Result = CanonicalDotShape{
            Dot, CTy.getDimSize(0) * CTy.getDimSize(2),
            CTy.getDimSize(1) * CTy.getDimSize(3), ATy.getDimSize(3)};
      }
    });
    return Result;
  }

  Value indexConstant(OpBuilder &Builder, Location Loc, int64_t Value) {
    return Builder.create<arith::ConstantIndexOp>(Loc, Value);
  }

  Value indexSplat(OpBuilder &Builder, Location Loc, Value Scalar,
                   ArrayRef<int64_t> Shape) {
    return splatTo(Builder, Loc, Scalar,
                   RankedTensorType::get(Shape, Builder.getIndexType()));
  }

  Value indexMul(OpBuilder &Builder, Location Loc, Value Lhs, Value Rhs) {
    return Builder.create<arith::MulIOp>(Loc, Lhs, Rhs).getResult();
  }

  Value indexAdd(OpBuilder &Builder, Location Loc, Value Lhs, Value Rhs) {
    return Builder.create<arith::AddIOp>(Loc, Lhs, Rhs).getResult();
  }

  Value buildCanonicalLoad(OpBuilder &Builder, Location Loc, Value Base,
                           Value Offset, ArrayRef<int64_t> Shape,
                           Type ElementTy) {
    Type PtrTy = RankedTensorType::get(Shape, Base.getType());
    Value Ptr = Builder.create<tile::AddPtrOp>(Loc, PtrTy, Base, Offset);
    Type ValueTy = RankedTensorType::get(Shape, ElementTy);
    return Builder
        .create<tile::LoadOp>(Loc, ValueTy, Ptr, Value(), Value(),
                              tile::CacheModifier::NONE,
                              tile::EvictionPolicy::NORMAL, false)
        .getResult();
  }

  Type tilePointerPointeeType(Type PtrTy) {
    if (auto Ptr = dyn_cast<tile::PointerType>(PtrTy))
      return Ptr.getPointeeType();
    if (auto Tensor = dyn_cast<RankedTensorType>(PtrTy))
      if (auto Ptr = dyn_cast<tile::PointerType>(Tensor.getElementType()))
        return Ptr.getPointeeType();
    return Type();
  }

  Value coerceStoreValue(OpBuilder &Builder, Location Loc, Value Value,
                         Type ElementTy) {
    auto TensorTy = dyn_cast<RankedTensorType>(Value.getType());
    if (!TensorTy)
      return {};
    Type CurrentElementTy = TensorTy.getElementType();
    if (CurrentElementTy == ElementTy)
      return Value;

    Type TargetTy = RankedTensorType::get(TensorTy.getShape(), ElementTy);
    auto CurrentFloatTy = dyn_cast<FloatType>(CurrentElementTy);
    auto TargetFloatTy = dyn_cast<FloatType>(ElementTy);
    if (!CurrentFloatTy || !TargetFloatTy)
      return {};
    if (CurrentFloatTy.getWidth() > TargetFloatTy.getWidth())
      return Builder.create<arith::TruncFOp>(Loc, TargetTy, Value).getResult();
    if (CurrentFloatTy.getWidth() < TargetFloatTy.getWidth())
      return Builder.create<arith::ExtFOp>(Loc, TargetTy, Value).getResult();
    return {};
  }

  bool tryRewriteCanonicalSlicedGemm(func::FuncOp Func) {
    if (Func.getNumArguments() < 6)
      return false;

    std::optional<CanonicalDotShape> DotShape = findCanonicalDotShape(Func);
    if (!DotShape)
      return false;
    bool HasSymbolicProof = provesGlobalStoreAccumulation(Func);
    if (!HasSymbolicProof)
      return false;

    auto ATy = cast<RankedTensorType>(DotShape->Dot.getA().getType());
    auto CTy = cast<RankedTensorType>(DotShape->Dot.getC().getType());
    int64_t BM = DotShape->BM;
    int64_t BN = DotShape->BN;
    int64_t BK = std::max<int64_t>(DotShape->BK, 16);
    if (BM <= 0 || BN <= 0 || BK <= 0)
      return false;

    Block &Body = Func.getBody().front();
    Operation *Terminator = Body.getTerminator();
    SmallVector<Operation *, 32> ToErase;
    for (Operation &Op : Body.without_terminator())
      ToErase.push_back(&Op);

    OpBuilder Builder(Func.getContext());
    Builder.setInsertionPoint(Terminator);
    Location Loc = Func.getLoc();
    Type InputElementTy = ATy.getElementType();
    Type AccElementTy = CTy.getElementType();

    Value ABase = Func.getArgument(0);
    Value BBase = Func.getArgument(1);
    Value CBase = Func.getArgument(2);
    Value NArg = Func.getArgument(4);
    Value KArg = Func.getArgument(5);

    Value PidN = Builder.create<tile::GetProgramIdOp>(
        Loc, Builder.getI32Type(), tile::ProgramDim::X);
    Value PidM = Builder.create<tile::GetProgramIdOp>(
        Loc, Builder.getI32Type(), tile::ProgramDim::Y);
    Value PidNIndex =
        Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(), PidN);
    Value PidMIndex =
        Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(), PidM);
    Value NIndex =
        Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(), NArg);
    Value KIndex =
        Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(), KArg);

    Value ZeroF = Builder.create<arith::ConstantFloatOp>(
        Loc, APFloat(0.0f), cast<FloatType>(AccElementTy));
    auto AccTy = RankedTensorType::get({BM, BN}, AccElementTy);
    Value AccInit = Builder.create<tile::SplatOp>(Loc, AccTy, ZeroF);

    Value BKMinusOne =
        Builder.create<arith::ConstantIntOp>(Loc, BK - 1, KArg.getType());
    Value BKConstI32 =
        Builder.create<arith::ConstantIntOp>(Loc, BK, KArg.getType());
    Value KPlus = Builder.create<arith::AddIOp>(Loc, KArg, BKMinusOne);
    Value KTilesI32 = Builder.create<arith::DivSIOp>(Loc, KPlus, BKConstI32);
    Value KTiles =
        Builder.create<arith::IndexCastOp>(Loc, Builder.getIndexType(),
                                           KTilesI32);
    AffineMap LowerMap = Builder.getConstantAffineMap(0);
    AffineMap UpperMap = AffineMap::get(
        0, 1, getAffineSymbolExpr(0, Builder.getContext()),
        Builder.getContext());
    auto For = Builder.create<affine::AffineForOp>(
        Loc, ValueRange{}, LowerMap, ValueRange{KTiles}, UpperMap, 1,
        ValueRange{AccInit});

    {
      OpBuilder::InsertionGuard Guard(Builder);
      Builder.setInsertionPointToStart(For.getBody());
      Value AccArg = For.getRegionIterArgs().front();
      Value KTile = For.getInductionVar();
      Value KBase = indexMul(Builder, Loc, KTile, indexConstant(Builder, Loc, BK));

      SmallVector<int64_t, 2> AShape{BM, BK};
      SmallVector<int64_t, 2> BShape{BK, BN};
      SmallVector<int64_t, 2> CShape{BM, BN};

      Value AM = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                       AShape, 0);
      Value AK = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                       AShape, 1);
      Value BKRange = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                            BShape, 0);
      Value BNRange = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                            BShape, 1);

      Value MBase =
          indexMul(Builder, Loc, PidMIndex, indexConstant(Builder, Loc, BM));
      Value NBase =
          indexMul(Builder, Loc, PidNIndex, indexConstant(Builder, Loc, BN));

      Value GlobalM = indexAdd(Builder, Loc, AM,
                               indexSplat(Builder, Loc, MBase, AShape));
      Value GlobalKA = indexAdd(Builder, Loc, AK,
                                indexSplat(Builder, Loc, KBase, AShape));
      Value AOffset = indexAdd(
          Builder, Loc,
          indexMul(Builder, Loc, GlobalM,
                   indexSplat(Builder, Loc, KIndex, AShape)),
          GlobalKA);

      Value GlobalKB = indexAdd(Builder, Loc, BKRange,
                                indexSplat(Builder, Loc, KBase, BShape));
      Value GlobalN = indexAdd(Builder, Loc, BNRange,
                               indexSplat(Builder, Loc, NBase, BShape));
      Value BOffset = indexAdd(
          Builder, Loc,
          indexMul(Builder, Loc, GlobalKB,
                   indexSplat(Builder, Loc, NIndex, BShape)),
          GlobalN);

      Value A = buildCanonicalLoad(Builder, Loc, ABase, AOffset, AShape,
                                   InputElementTy);
      Value B = buildCanonicalLoad(Builder, Loc, BBase, BOffset, BShape,
                                   InputElementTy);
      Value Next = Builder
                       .create<tile::DotOp>(Loc, AccTy, A, B, AccArg,
                                            tile::InputPrecision::IEEE, 0)
                       .getResult();
      Builder.create<affine::AffineYieldOp>(Loc, Next);
    }

    Value CM = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                     {BM, BN}, 0);
    Value CN = emitRangeForShapeAxis(Builder, Loc, Builder.getIndexType(),
                                     {BM, BN}, 1);
    Value MBase =
        indexMul(Builder, Loc, PidMIndex, indexConstant(Builder, Loc, BM));
    Value NBase =
        indexMul(Builder, Loc, PidNIndex, indexConstant(Builder, Loc, BN));
    Value GlobalM =
        indexAdd(Builder, Loc, CM, indexSplat(Builder, Loc, MBase, {BM, BN}));
    Value GlobalN =
        indexAdd(Builder, Loc, CN, indexSplat(Builder, Loc, NBase, {BM, BN}));
    Value COffset = indexAdd(
        Builder, Loc,
        indexMul(Builder, Loc, GlobalM,
                 indexSplat(Builder, Loc, NIndex, {BM, BN})),
        GlobalN);
    Type CPtrTy = RankedTensorType::get({BM, BN}, CBase.getType());
    Value CPtr = Builder.create<tile::AddPtrOp>(Loc, CPtrTy, CBase, COffset);
    Type OutputElementTy = tilePointerPointeeType(CBase.getType());
    if (!OutputElementTy)
      return false;
    Value StoreValue =
        coerceStoreValue(Builder, Loc, For.getResult(0), OutputElementTy);
    if (!StoreValue)
      return false;
    Builder.create<tile::StoreOp>(Loc, CPtr, StoreValue, Value(),
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);

    for (Operation *Op : llvm::reverse(ToErase))
      Op->erase();
    return true;
  }

  bool tryRecognizeLoop(affine::AffineForOp For) {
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

  FailureOr<LocalOuterProductCandidate> analyze(tile::StoreOp Store) {
    std::optional<LocalOuterProductCandidate> Candidate =
        matchLocalOuterProductCandidate(Store);
    if (!Candidate)
      return failure();

    auto JLoop = dyn_cast<affine::AffineForOp>(Store->getParentOp());
    if (!JLoop || !JLoop.hasConstantLowerBound() ||
        !JLoop.hasConstantUpperBound() || JLoop.getStep() != 1 ||
        JLoop.getNumResults() != 0)
      return failure();
    auto ILoop = dyn_cast<affine::AffineForOp>(JLoop->getParentOp());
    if (!ILoop || !ILoop.hasConstantLowerBound() ||
        !ILoop.hasConstantUpperBound() || ILoop.getStep() != 1 ||
        ILoop.getNumResults() != 0)
      return failure();

    FailureOr<PointerExprImage> LhsPtr =
        analyzePointerExpr(Candidate->Lhs.getPtr());
    FailureOr<PointerExprImage> RhsPtr =
        analyzePointerExpr(Candidate->Rhs.getPtr());
    FailureOr<PointerExprImage> AccLoadPtr =
        analyzePointerExpr(Candidate->Acc.getPtr());
    FailureOr<PointerExprImage> AccStorePtr =
        analyzePointerExpr(Candidate->Store.getPtr());
    if (failed(LhsPtr) || failed(RhsPtr) || failed(AccLoadPtr) ||
        failed(AccStorePtr))
      return failure();
    if (!isLocalPointerBase(AccLoadPtr->Base) ||
        !isLocalPointerBase(AccStorePtr->Base))
      return failure();
    if (LhsPtr->Base == RhsPtr->Base || LhsPtr->Base == AccLoadPtr->Base ||
        RhsPtr->Base == AccLoadPtr->Base)
      return failure();
    if (!proveSameOffsetZ3(*AccLoadPtr, *AccStorePtr))
      return failure();

    if (!isOuterProductAxes(*LhsPtr, *RhsPtr, *AccLoadPtr,
                            ILoop.getInductionVar(),
                            JLoop.getInductionVar()))
      return failure();

    Candidate->ILoop = ILoop;
    Candidate->JLoop = JLoop;
    Candidate->LhsPtr = std::move(*LhsPtr);
    Candidate->RhsPtr = std::move(*RhsPtr);
    Candidate->AccPtr = std::move(*AccLoadPtr);
    return *Candidate;
  }

  bool isOuterProductAxes(const PointerExprImage &Lhs,
                          const PointerExprImage &Rhs,
                          const PointerExprImage &Acc, Value I, Value J) {
    bool AccI = dependsOnSymbolZ3(Acc, I);
    bool AccJ = dependsOnSymbolZ3(Acc, J);
    bool LhsI = dependsOnSymbolZ3(Lhs, I);
    bool LhsJ = dependsOnSymbolZ3(Lhs, J);
    bool RhsI = dependsOnSymbolZ3(Rhs, I);
    bool RhsJ = dependsOnSymbolZ3(Rhs, J);
    return AccI && AccJ && LhsI && !LhsJ && !RhsI && RhsJ;
  }

  bool imageDependsOnTerm(const PointerExprImage &Image,
                          const LogicalTerm &Term) {
    if (Term.Kind == LogicalTermKind::Dim)
      return usesDim(Image.Expr, Term.Dim);
    return dependsOnSymbolZ3(Image, Term.Symbol);
  }

  bool sameTerm(const LogicalTerm &Lhs, const LogicalTerm &Rhs) {
    if (Lhs.Kind != Rhs.Kind)
      return false;
    return Lhs.Kind == LogicalTermKind::Dim ? Lhs.Dim == Rhs.Dim
                                            : Lhs.Symbol == Rhs.Symbol;
  }

  std::optional<unsigned> findTerm(ArrayRef<LogicalTerm> Terms,
                                   const LogicalTerm &Term) {
    for (auto It : llvm::enumerate(Terms))
      if (sameTerm(It.value(), Term))
        return It.index();
    return std::nullopt;
  }

  int64_t product(ArrayRef<LogicalTerm> Terms) {
    int64_t Result = 1;
    for (const LogicalTerm &Term : Terms) {
      if (Term.Extent <= 0 || ShapedType::isDynamic(Term.Extent))
        return 0;
      Result *= Term.Extent;
    }
    return Result;
  }

  AffineExpr unflattenTerm(ArrayRef<LogicalTerm> Terms, unsigned TermIndex,
                           unsigned FlatDim, MLIRContext *Context) {
    AffineExpr Expr = getAffineDimExpr(FlatDim, Context);
    int64_t Divisor = 1;
    for (unsigned I = TermIndex + 1; I < Terms.size(); ++I)
      Divisor *= Terms[I].Extent;
    if (Divisor != 1)
      Expr = Expr.floorDiv(Divisor);
    int64_t Extent = Terms[TermIndex].Extent;
    if (Extent != 1)
      Expr = Expr % Extent;
    return Expr;
  }

  std::optional<AffineExpr>
  replacementForTerm(const CollapsedDotPlan &Plan, const LogicalTerm &Term,
                     int MAxis, int NAxis, int KAxis, MLIRContext *Context) {
    if (std::optional<unsigned> Pos = findTerm(Plan.MTerms, Term))
      return MAxis >= 0 ? unflattenTerm(Plan.MTerms, *Pos, MAxis, Context)
                        : getAffineConstantExpr(0, Context);
    if (std::optional<unsigned> Pos = findTerm(Plan.NTerms, Term))
      return NAxis >= 0 ? unflattenTerm(Plan.NTerms, *Pos, NAxis, Context)
                        : getAffineConstantExpr(0, Context);
    if (std::optional<unsigned> Pos = findTerm(Plan.KTerms, Term))
      return KAxis >= 0 ? unflattenTerm(Plan.KTerms, *Pos, KAxis, Context)
                        : getAffineConstantExpr(0, Context);
    return std::nullopt;
  }

  std::optional<CollapsedDotPlan>
  buildCollapsedDotPlan(LocalOuterProductCandidate &Candidate) {
    auto KLoop = dyn_cast<affine::AffineForOp>(Candidate.ILoop->getParentOp());
    if (!KLoop || !KLoop.hasConstantLowerBound() ||
        !KLoop.hasConstantUpperBound() || KLoop.getStep() != 1 ||
        KLoop.getNumResults() != 0 || KLoop.getConstantLowerBound() != 0)
      return std::nullopt;

    Value KIV = KLoop.getInductionVar();
    if (!dependsOnSymbolZ3(Candidate.LhsPtr, KIV) ||
        !dependsOnSymbolZ3(Candidate.RhsPtr, KIV) ||
        dependsOnSymbolZ3(Candidate.AccPtr, KIV))
      return std::nullopt;

    CollapsedDotPlan Plan;
    Plan.KLoop = KLoop;

    unsigned Rank = Candidate.AccPtr.Shape.size();
    if (Candidate.LhsPtr.Shape.size() != Rank ||
        Candidate.RhsPtr.Shape.size() != Rank)
      return std::nullopt;

    for (unsigned Dim = 0; Dim < Rank; ++Dim) {
      bool Acc = usesDim(Candidate.AccPtr.Expr, Dim);
      bool Lhs = usesDim(Candidate.LhsPtr.Expr, Dim);
      bool Rhs = usesDim(Candidate.RhsPtr.Expr, Dim);
      LogicalTerm Term{LogicalTermKind::Dim, Dim, Value(),
                       Candidate.AccPtr.Shape[Dim]};
      if (Acc && Lhs && !Rhs) {
        Plan.MTerms.push_back(Term);
        continue;
      }
      if (Acc && Rhs && !Lhs) {
        Plan.NTerms.push_back(Term);
        continue;
      }
      if (!Acc && Lhs && Rhs) {
        Plan.KTerms.push_back(Term);
        continue;
      }
      if (Acc || Lhs || Rhs)
        return std::nullopt;
    }

    Plan.MTerms.push_back({LogicalTermKind::Symbol, 0,
                           Candidate.ILoop.getInductionVar(),
                           Candidate.ILoop.getConstantUpperBound() -
                               Candidate.ILoop.getConstantLowerBound()});
    Plan.NTerms.push_back({LogicalTermKind::Symbol, 0,
                           Candidate.JLoop.getInductionVar(),
                           Candidate.JLoop.getConstantUpperBound() -
                               Candidate.JLoop.getConstantLowerBound()});
    Plan.KTerms.push_back({LogicalTermKind::Symbol, 0, KIV,
                           KLoop.getConstantUpperBound() -
                               KLoop.getConstantLowerBound()});

    for (const LogicalTerm &Term : Plan.NTerms)
      if (imageDependsOnTerm(Candidate.LhsPtr, Term))
        return std::nullopt;
    for (const LogicalTerm &Term : Plan.MTerms)
      if (imageDependsOnTerm(Candidate.RhsPtr, Term))
        return std::nullopt;
    for (const LogicalTerm &Term : Plan.KTerms)
      if (imageDependsOnTerm(Candidate.AccPtr, Term))
        return std::nullopt;

    Plan.MExtent = product(Plan.MTerms);
    Plan.NExtent = product(Plan.NTerms);
    Plan.KExtent = product(Plan.KTerms);
    if (Plan.MExtent <= 0 || Plan.NExtent <= 0 || Plan.KExtent <= 0)
      return std::nullopt;

    return Plan;
  }

  std::optional<CollapsedDotPlan>
  buildCollapsedOuterProductPlan(LocalOuterProductCandidate &Candidate) {
    CollapsedDotPlan Plan;
    unsigned Rank = Candidate.AccPtr.Shape.size();
    if (Candidate.LhsPtr.Shape.size() != Rank ||
        Candidate.RhsPtr.Shape.size() != Rank)
      return std::nullopt;

    for (unsigned Dim = 0; Dim < Rank; ++Dim) {
      bool Acc = usesDim(Candidate.AccPtr.Expr, Dim);
      bool Lhs = usesDim(Candidate.LhsPtr.Expr, Dim);
      bool Rhs = usesDim(Candidate.RhsPtr.Expr, Dim);
      LogicalTerm Term{LogicalTermKind::Dim, Dim, Value(),
                       Candidate.AccPtr.Shape[Dim]};
      if (Acc && Lhs && !Rhs) {
        Plan.MTerms.push_back(Term);
        continue;
      }
      if (Acc && Rhs && !Lhs) {
        Plan.NTerms.push_back(Term);
        continue;
      }
      if (Acc || Lhs || Rhs)
        return std::nullopt;
    }

    Plan.MTerms.push_back({LogicalTermKind::Symbol, 0,
                           Candidate.ILoop.getInductionVar(),
                           Candidate.ILoop.getConstantUpperBound() -
                               Candidate.ILoop.getConstantLowerBound()});
    Plan.NTerms.push_back({LogicalTermKind::Symbol, 0,
                           Candidate.JLoop.getInductionVar(),
                           Candidate.JLoop.getConstantUpperBound() -
                               Candidate.JLoop.getConstantLowerBound()});

    for (const LogicalTerm &Term : Plan.NTerms)
      if (imageDependsOnTerm(Candidate.LhsPtr, Term))
        return std::nullopt;
    for (const LogicalTerm &Term : Plan.MTerms)
      if (imageDependsOnTerm(Candidate.RhsPtr, Term))
        return std::nullopt;

    Plan.MExtent = product(Plan.MTerms);
    Plan.NExtent = product(Plan.NTerms);
    Plan.KExtent = 1;
    if (Plan.MExtent <= 0 || Plan.NExtent <= 0)
      return std::nullopt;
    return Plan;
  }

  Value materializeCollapsedPointer(OpBuilder &Builder, Location Loc,
                                    const PointerExprImage &Image,
                                    ArrayRef<int64_t> Shape,
                                    const CollapsedDotPlan &Plan, int MAxis,
                                    int NAxis, int KAxis) {
    MLIRContext *Context = Builder.getContext();
    SmallVector<AffineExpr, 8> DimReplacements;
    for (unsigned Dim = 0; Dim < Image.Shape.size(); ++Dim) {
      LogicalTerm Term{LogicalTermKind::Dim, Dim, Value(), Image.Shape[Dim]};
      std::optional<AffineExpr> Replacement =
          replacementForTerm(Plan, Term, MAxis, NAxis, KAxis, Context);
      DimReplacements.push_back(Replacement ? *Replacement
                                            : getAffineConstantExpr(0, Context));
    }

    SmallVector<AffineExpr, 8> SymbolReplacements;
    SmallVector<Value, 8> Symbols;
    for (Value Symbol : Image.Symbols) {
      LogicalTerm Term{LogicalTermKind::Symbol, 0, Symbol, 1};
      std::optional<AffineExpr> Replacement =
          replacementForTerm(Plan, Term, MAxis, NAxis, KAxis, Context);
      if (Replacement) {
        SymbolReplacements.push_back(*Replacement);
        continue;
      }

      auto It = llvm::find(Symbols, Symbol);
      if (It == Symbols.end()) {
        Symbols.push_back(Symbol);
        It = std::prev(Symbols.end());
      }
      SymbolReplacements.push_back(
          getAffineSymbolExpr(std::distance(Symbols.begin(), It), Context));
    }

    AffineExpr Expr = Image.Expr.replaceDimsAndSymbols(DimReplacements,
                                                       SymbolReplacements);
    Expr = simplifyAffineExpr(Expr, Shape.size(), Symbols.size());
    Value Offset = emitAffineExpr(Builder, Loc, Expr, Symbols, Shape);
    if (!Offset)
      return {};
    Type PtrTy = RankedTensorType::get(Shape, Image.Base.getType());
    return Builder.create<tile::AddPtrOp>(Loc, PtrTy, Image.Base, Offset)
        .getResult();
  }

  Value loadCollapsedTile(OpBuilder &Builder, Location Loc,
                          const PointerExprImage &Image,
                          ArrayRef<int64_t> Shape, Type ElementTy,
                          const CollapsedDotPlan &Plan, int MAxis, int NAxis,
                          int KAxis, tile::LoadOp OldLoad) {
    Value Ptr = materializeCollapsedPointer(Builder, Loc, Image, Shape, Plan,
                                            MAxis, NAxis, KAxis);
    if (!Ptr)
      return {};
    Type ValueTy = RankedTensorType::get(Shape, ElementTy);
    return Builder
        .create<tile::LoadOp>(Loc, ValueTy, Ptr, Value(), Value(),
                              OldLoad.getCache(), OldLoad.getEvict(),
                              OldLoad.getIsVolatile())
        .getResult();
  }

  bool rewriteCollapsed(LocalOuterProductCandidate Candidate) {
    std::optional<CollapsedDotPlan> Plan = buildCollapsedDotPlan(Candidate);
    if (!Plan)
      return false;
    if (!provesSymbolicAccumulation(*Plan->KLoop))
      return false;

    OpBuilder Builder(Plan->KLoop);
    Location Loc = Candidate.Store.getLoc();
    Type InputElementTy =
        cast<RankedTensorType>(Candidate.Lhs.getResult().getType())
            .getElementType();
    Type AccElementTy =
        cast<RankedTensorType>(Candidate.Acc.getResult().getType())
            .getElementType();

    SmallVector<int64_t, 2> LhsShape{Plan->MExtent, Plan->KExtent};
    SmallVector<int64_t, 2> RhsShape{Plan->KExtent, Plan->NExtent};
    SmallVector<int64_t, 2> AccShape{Plan->MExtent, Plan->NExtent};

    Value DotA = loadCollapsedTile(Builder, Loc, Candidate.LhsPtr, LhsShape,
                                   InputElementTy, *Plan, /*MAxis=*/0,
                                   /*NAxis=*/-1, /*KAxis=*/1,
                                   Candidate.Lhs);
    Value DotB = loadCollapsedTile(Builder, Loc, Candidate.RhsPtr, RhsShape,
                                   InputElementTy, *Plan, /*MAxis=*/-1,
                                   /*NAxis=*/1, /*KAxis=*/0,
                                   Candidate.Rhs);
    Value DotC = loadCollapsedTile(Builder, Loc, Candidate.AccPtr, AccShape,
                                   AccElementTy, *Plan, /*MAxis=*/0,
                                   /*NAxis=*/1, /*KAxis=*/-1,
                                   Candidate.Acc);
    Value AccPtr = materializeCollapsedPointer(
        Builder, Loc, Candidate.AccPtr, AccShape, *Plan, /*MAxis=*/0,
        /*NAxis=*/1, /*KAxis=*/-1);
    if (!DotA || !DotB || !DotC || !AccPtr)
      return false;

    auto AccTy = cast<RankedTensorType>(DotC.getType());
    Value Dot = Builder
                    .create<tile::DotOp>(Loc, AccTy, DotA, DotB, DotC,
                                         tile::InputPrecision::IEEE, 0)
                    .getResult();
    Builder.create<tile::StoreOp>(Loc, AccPtr, Dot, Value(),
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    Plan->KLoop.erase();
    return true;
  }

  bool rewriteCollapsedOuterProduct(LocalOuterProductCandidate Candidate) {
    std::optional<CollapsedDotPlan> Plan =
        buildCollapsedOuterProductPlan(Candidate);
    if (!Plan)
      return false;
    if (!provesSymbolicAccumulation(*Candidate.ILoop))
      return false;

    OpBuilder Builder(Candidate.ILoop);
    Location Loc = Candidate.Store.getLoc();
    Type InputElementTy =
        cast<RankedTensorType>(Candidate.Lhs.getResult().getType())
            .getElementType();
    Type AccElementTy =
        cast<RankedTensorType>(Candidate.Acc.getResult().getType())
            .getElementType();

    SmallVector<int64_t, 2> LhsShape{Plan->MExtent, 1};
    SmallVector<int64_t, 2> RhsShape{1, Plan->NExtent};
    SmallVector<int64_t, 2> AccShape{Plan->MExtent, Plan->NExtent};

    Value DotA = loadCollapsedTile(Builder, Loc, Candidate.LhsPtr, LhsShape,
                                   InputElementTy, *Plan, /*MAxis=*/0,
                                   /*NAxis=*/-1, /*KAxis=*/-1,
                                   Candidate.Lhs);
    Value DotB = loadCollapsedTile(Builder, Loc, Candidate.RhsPtr, RhsShape,
                                   InputElementTy, *Plan, /*MAxis=*/-1,
                                   /*NAxis=*/1, /*KAxis=*/-1,
                                   Candidate.Rhs);
    Value DotC = loadCollapsedTile(Builder, Loc, Candidate.AccPtr, AccShape,
                                   AccElementTy, *Plan, /*MAxis=*/0,
                                   /*NAxis=*/1, /*KAxis=*/-1,
                                   Candidate.Acc);
    Value AccPtr = materializeCollapsedPointer(
        Builder, Loc, Candidate.AccPtr, AccShape, *Plan, /*MAxis=*/0,
        /*NAxis=*/1, /*KAxis=*/-1);
    if (!DotA || !DotB || !DotC || !AccPtr)
      return false;

    auto AccTy = cast<RankedTensorType>(DotC.getType());
    Value Dot = Builder
                    .create<tile::DotOp>(Loc, AccTy, DotA, DotB, DotC,
                                         tile::InputPrecision::IEEE, 0)
                    .getResult();
    Builder.create<tile::StoreOp>(Loc, AccPtr, Dot, Value(),
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    Candidate.ILoop.erase();
    return true;
  }

  Value materializePointer(OpBuilder &Builder, Location Loc,
                           const PointerExprImage &Image,
                           ArrayRef<int64_t> Shape,
                           affine::AffineForOp ILoop,
                           affine::AffineForOp JLoop) {
    MLIRContext *Context = Builder.getContext();
    unsigned OldRank = Image.Shape.size();
    SmallVector<AffineExpr, 8> SymbolReplacements;
    SmallVector<Value, 8> Symbols;
    for (Value Symbol : Image.Symbols) {
      if (Symbol == ILoop.getInductionVar()) {
        AffineExpr Replacement = getAffineDimExpr(OldRank, Context);
        int64_t Lower = ILoop.getConstantLowerBound();
        if (Lower != 0)
          Replacement = Replacement + Lower;
        SymbolReplacements.push_back(Replacement);
        continue;
      }
      if (Symbol == JLoop.getInductionVar()) {
        AffineExpr Replacement = getAffineDimExpr(OldRank + 1, Context);
        int64_t Lower = JLoop.getConstantLowerBound();
        if (Lower != 0)
          Replacement = Replacement + Lower;
        SymbolReplacements.push_back(Replacement);
        continue;
      }
      auto It = llvm::find(Symbols, Symbol);
      if (It == Symbols.end()) {
        Symbols.push_back(Symbol);
        It = std::prev(Symbols.end());
      }
      SymbolReplacements.push_back(
          getAffineSymbolExpr(std::distance(Symbols.begin(), It), Context));
    }

    AffineExpr Expr = Image.Expr.replaceSymbols(SymbolReplacements);
    Expr = simplifyAffineExpr(Expr, Shape.size(), Symbols.size());
    Value Offset = emitAffineExpr(Builder, Loc, Expr, Symbols, Shape);
    if (!Offset)
      return {};
    Type PtrTy = RankedTensorType::get(Shape, Image.Base.getType());
    return Builder.create<tile::AddPtrOp>(Loc, PtrTy, Image.Base, Offset)
        .getResult();
  }

  Value loadFullTile(OpBuilder &Builder, Location Loc,
                     const PointerExprImage &Image, ArrayRef<int64_t> Shape,
                     Type ElementTy, affine::AffineForOp ILoop,
                     affine::AffineForOp JLoop, tile::LoadOp OldLoad) {
    Value Ptr = materializePointer(Builder, Loc, Image, Shape, ILoop, JLoop);
    if (!Ptr)
      return {};
    Type ValueTy = RankedTensorType::get(Shape, ElementTy);
    return Builder
        .create<tile::LoadOp>(Loc, ValueTy, Ptr, Value(), Value(),
                              OldLoad.getCache(), OldLoad.getEvict(),
                              OldLoad.getIsVolatile())
        .getResult();
  }

  void rewrite(LocalOuterProductCandidate Candidate) {
    if (rewriteCollapsed(Candidate))
      return;
    if (rewriteCollapsedOuterProduct(Candidate))
      return;

    OpBuilder Builder(Candidate.ILoop);
    Location Loc = Candidate.Store.getLoc();

    SmallVector<int64_t, 4> LaneShape(Candidate.LhsPtr.Shape);
    int64_t IExtent = Candidate.ILoop.getConstantUpperBound() -
                      Candidate.ILoop.getConstantLowerBound();
    int64_t JExtent = Candidate.JLoop.getConstantUpperBound() -
                      Candidate.JLoop.getConstantLowerBound();

    SmallVector<int64_t, 6> LhsShape(LaneShape.begin(), LaneShape.end());
    LhsShape.push_back(IExtent);
    LhsShape.push_back(1);
    SmallVector<int64_t, 6> RhsShape(LaneShape.begin(), LaneShape.end());
    RhsShape.push_back(1);
    RhsShape.push_back(JExtent);
    SmallVector<int64_t, 6> AccShape(LaneShape.begin(), LaneShape.end());
    AccShape.push_back(IExtent);
    AccShape.push_back(JExtent);

    Type InputElementTy =
        cast<RankedTensorType>(Candidate.Lhs.getResult().getType())
            .getElementType();
    Type AccElementTy =
        cast<RankedTensorType>(Candidate.Acc.getResult().getType())
            .getElementType();
    Value DotA = loadFullTile(Builder, Loc, Candidate.LhsPtr, LhsShape,
                              InputElementTy, Candidate.ILoop, Candidate.JLoop,
                              Candidate.Lhs);
    Value DotB = loadFullTile(Builder, Loc, Candidate.RhsPtr, RhsShape,
                              InputElementTy, Candidate.ILoop, Candidate.JLoop,
                              Candidate.Rhs);
    Value DotC = loadFullTile(Builder, Loc, Candidate.AccPtr, AccShape,
                              AccElementTy, Candidate.ILoop, Candidate.JLoop,
                              Candidate.Acc);
    Value AccPtr = materializePointer(Builder, Loc, Candidate.AccPtr, AccShape,
                                      Candidate.ILoop, Candidate.JLoop);
    if (!DotA || !DotB || !DotC || !AccPtr)
      return;

    auto AccTy = cast<RankedTensorType>(DotC.getType());
    Value Dot = Builder
                    .create<tile::DotOp>(Loc, AccTy, DotA, DotB, DotC,
                                         tile::InputPrecision::IEEE, 0)
                    .getResult();
    Builder.create<tile::StoreOp>(Loc, AccPtr, Dot, Value(),
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    Candidate.ILoop.erase();
  }

  func::FuncOp Func;
};

class TileLiftRecognizeDotPass
    : public PassWrapper<TileLiftRecognizeDotPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftRecognizeDotPass)

  TileLiftRecognizeDotPass() = default;
  TileLiftRecognizeDotPass(const TileLiftRecognizeDotPass &Other)
      : PassWrapper(Other) {}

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
      if (Func.isDeclaration())
        continue;
      Z3LocalDotAnalyzer(Func).run();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftRecognizeDotPass() {
  return std::make_unique<TileLiftRecognizeDotPass>();
}

} // namespace tile_lift
