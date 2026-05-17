#include "TileLift/Passes.h"

#include "TileLift/AccessAnalysis.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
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
  Value Yielded;
  int64_t UpperBound;
  RankedTensorType ReduceTy;
  CombineKind Kind;
  Operation *Combiner = nullptr;
  tile::LoadOp Load;
  SmallVector<Value, 4> InsertIndices;
};

static bool sameShape(ArrayRef<int64_t> A, ArrayRef<int64_t> B) {
  return A.size() == B.size() && llvm::equal(A, B);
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

static FailureOr<PointerImage> analyzePointer(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return analyzePointer(Trans.getSrc());

  auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>();
  if (!AddPtr) {
    MLIRContext *Context = Ptr.getContext();
    return PointerImage{
        Ptr, TileExprImage{getAffineConstantExpr(0, Context), {}, {}}};
  }

  FailureOr<PointerImage> Base = analyzePointer(AddPtr.getPtr());
  FailureOr<TileExprImage> Offset = analyzeTileExpr(AddPtr.getOffset());
  if (failed(Base) || failed(Offset))
    return failure();

  FailureOr<TileExprImage> Total =
      mergeAdd(std::move(Base->Offset), std::move(*Offset));
  if (failed(Total))
    return failure();
  return PointerImage{Base->Base, std::move(*Total)};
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
    Value = Splat.getSrc();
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
  return isa<arith::ConstantOp, arith::AddIOp, arith::AddFOp, arith::MulIOp,
             arith::MulFOp, arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp,
             arith::TruncIOp, arith::DivSIOp, arith::FloorDivSIOp,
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

static tile::LoadOp loadInput(Value Input) {
  if (auto Ext = Input.getDefiningOp<arith::ExtFOp>())
    return Ext.getIn().getDefiningOp<tile::LoadOp>();
  return Input.getDefiningOp<tile::LoadOp>();
}

static bool sameIndices(ValueRange Lhs, ValueRange Rhs) {
  return Lhs.size() == Rhs.size() && llvm::equal(Lhs, Rhs);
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

static FailureOr<Value> buildExpandedLoad(OpBuilder &Builder, Location Loc,
                                          const ReductionMatch &Match) {
  tile::LoadOp Load = Match.Load;
  if (Load.getMask() || Load.getOther())
    return failure();

  FailureOr<PointerImage> Ptr = analyzePointer(Load.getPtr());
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

template <typename ForOpT>
static bool rewriteLoop(ForOpT For, const ReductionMatch &Match) {
  OpBuilder Builder(For);
  FailureOr<Value> ExpandedLoad =
      buildExpandedLoad(Builder, For.getLoc(), Match);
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

static std::optional<ReductionMatch> matchAffineFor(affine::AffineForOp For) {
  if (For.getRegionIterArgs().size() != 1 || For.getNumResults() != 1 ||
      !For.hasConstantLowerBound() || !For.hasConstantUpperBound() ||
      For.getConstantLowerBound() != 0 || For.getStep() != 1)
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
  tile::LoadOp Load = loadInput(Combiner->second);
  if (!ReduceTy || !Load || Load.getResult().getType() != ReduceTy ||
      !hasIdentityInit(For.getInits().front(), Combiner->first) ||
      !loopBodyIsPureSlice(For.getBody(), Yield.getOperand(0)))
    return std::nullopt;

  return ReductionMatch{For.getInductionVar(),
                        AccArg,
                        For.getInits().front(),
                        Yield.getOperand(0),
                        For.getConstantUpperBound(),
                        ReduceTy,
                        Combiner->first,
                        Yield.getOperand(0).getDefiningOp(),
                        Load,
                        std::move(InsertIndices)};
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
  tile::LoadOp Load = loadInput(Combiner->second);
  if (!ReduceTy || !Load || Load.getResult().getType() != ReduceTy ||
      !hasIdentityInit(For.getInitArgs().front(), Combiner->first) ||
      !loopBodyIsPureSlice(For.getBody(), Yield.getOperand(0)))
    return std::nullopt;

  return ReductionMatch{For.getInductionVar(),
                        AccArg,
                        For.getInitArgs().front(),
                        Yield.getOperand(0),
                        *Upper,
                        ReduceTy,
                        Combiner->first,
                        Yield.getOperand(0).getDefiningOp(),
                        Load,
                        std::move(InsertIndices)};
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
