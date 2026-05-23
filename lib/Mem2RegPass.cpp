#include "TileLift/AccessAnalysis.h"
#include "TileLift/Passes.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace tile_lift {
namespace {

enum class AliasResult { MustAlias, NoAlias, MayAlias };

struct MemoryAccess {
  AccessImage Image;
  Value Mask;
  Type ValueType;
};

struct MemoryState {
  MemoryAccess Access;
  Value Current;
  bool StoreBackAfterLoop = false;
  Value StoreBackPtr;
  Value StoreBackMask;
  bool LoopCarried = false;
};

struct StagedLocalStore {
  tile::StoreOp Store;
  tile::LoadOp Producer;
  Value GlobalBase;
  AffineExpr GlobalExpr;
  SmallVector<Value, 4> GlobalSymbols;
  AffineExpr LocalBaseExpr;
  SmallVector<Value, 4> LocalSymbols;
  SmallVector<int64_t, 4> LocalShape;
  SmallVector<int64_t, 4> Strides;
};

static bool isLocalBase(Value Base) {
  auto MakePtr = Base.getDefiningOp<tile::MakePtrOp>();
  return MakePtr && MakePtr->hasAttr("tile.alloca");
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

static tile::MakePtrOp localMakePtrBase(Value Ptr) {
  Value Root = pointerRoot(Ptr);
  if (!Root)
    return {};
  auto MakePtr = Root.getDefiningOp<tile::MakePtrOp>();
  if (MakePtr && MakePtr->hasAttr("tile.alloca"))
    return MakePtr;
  return {};
}

static tile::AddPtrOp addPtr(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return addPtr(Trans.getSrc());
  return Ptr.getDefiningOp<tile::AddPtrOp>();
}

static void appendUnique(SmallVectorImpl<Value> &Values, ArrayRef<Value> New) {
  for (Value Value : New)
    if (!llvm::is_contained(Values, Value))
      Values.push_back(Value);
}

static AffineExpr remapSymbols(AffineExpr Expr, ArrayRef<Value> OldSymbols,
                               ArrayRef<Value> NewSymbols) {
  SmallVector<AffineExpr, 4> Replacements;
  Replacements.reserve(OldSymbols.size());
  MLIRContext *Context = Expr.getContext();
  for (Value Symbol : OldSymbols) {
    auto It = llvm::find(NewSymbols, Symbol);
    if (It == NewSymbols.end())
      return {};
    Replacements.push_back(
        getAffineSymbolExpr(std::distance(NewSymbols.begin(), It), Context));
  }
  return Expr.replaceSymbols(Replacements);
}

static bool collectLinearFull(AffineExpr Expr,
                              MutableArrayRef<int64_t> DimCoeffs,
                              MutableArrayRef<int64_t> SymbolCoeffs,
                              int64_t &Constant) {
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
    if (Dim.getPosition() >= DimCoeffs.size())
      return false;
    ++DimCoeffs[Dim.getPosition()];
    return true;
  }
  if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
    if (Symbol.getPosition() >= SymbolCoeffs.size())
      return false;
    ++SymbolCoeffs[Symbol.getPosition()];
    return true;
  }
  if (auto Cst = Expr.dyn_cast<AffineConstantExpr>()) {
    Constant += Cst.getValue();
    return true;
  }

  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return false;

  if (Binary.getKind() == AffineExprKind::Add)
    return collectLinearFull(Binary.getLHS(), DimCoeffs, SymbolCoeffs,
                             Constant) &&
           collectLinearFull(Binary.getRHS(), DimCoeffs, SymbolCoeffs,
                             Constant);

  if (Binary.getKind() != AffineExprKind::Mul)
    return false;

  auto LhsConstant = Binary.getLHS().dyn_cast<AffineConstantExpr>();
  auto RhsConstant = Binary.getRHS().dyn_cast<AffineConstantExpr>();
  AffineExpr NonConstant;
  int64_t Scale;
  if (LhsConstant) {
    Scale = LhsConstant.getValue();
    NonConstant = Binary.getRHS();
  } else if (RhsConstant) {
    Scale = RhsConstant.getValue();
    NonConstant = Binary.getLHS();
  } else {
    return false;
  }

  SmallVector<int64_t, 4> InnerDimCoeffs(DimCoeffs.size());
  SmallVector<int64_t, 4> InnerSymbolCoeffs(SymbolCoeffs.size());
  int64_t InnerConstant = 0;
  if (!collectLinearFull(NonConstant, InnerDimCoeffs, InnerSymbolCoeffs,
                         InnerConstant))
    return false;
  for (auto It : llvm::enumerate(InnerDimCoeffs))
    DimCoeffs[It.index()] += Scale * It.value();
  for (auto It : llvm::enumerate(InnerSymbolCoeffs))
    SymbolCoeffs[It.index()] += Scale * It.value();
  Constant += Scale * InnerConstant;
  return true;
}

static AffineExpr buildLinearExpr(ArrayRef<int64_t> DimCoeffs,
                                  ArrayRef<int64_t> SymbolCoeffs,
                                  int64_t Constant, MLIRContext *Context) {
  AffineExpr Result = getAffineConstantExpr(Constant, Context);
  for (auto It : llvm::enumerate(DimCoeffs))
    if (It.value() != 0)
      Result = Result + getAffineDimExpr(It.index(), Context) * It.value();
  for (auto It : llvm::enumerate(SymbolCoeffs))
    if (It.value() != 0)
      Result = Result + getAffineSymbolExpr(It.index(), Context) * It.value();
  return Result;
}

static std::optional<int64_t> constantAffineExpr(AffineExpr Expr) {
  auto Constant = Expr.dyn_cast<AffineConstantExpr>();
  if (!Constant)
    return std::nullopt;
  return Constant.getValue();
}

static std::optional<int64_t> constantIndexValue(Value Value) {
  if (auto Constant = Value.getDefiningOp<arith::ConstantIndexOp>())
    return Constant.value();
  if (auto Constant = Value.getDefiningOp<arith::ConstantOp>()) {
    if (auto Attr = dyn_cast<IntegerAttr>(Constant.getValue()))
      return Attr.getInt();
  }
  return std::nullopt;
}

static std::optional<int64_t> constantAffineForLowerBound(
    affine::AffineForOp For) {
  if (!For.hasConstantLowerBound())
    return std::nullopt;
  return For.getConstantLowerBound();
}

static std::optional<int64_t> constantAffineForUpperBound(
    affine::AffineForOp For) {
  if (!For.hasConstantUpperBound())
    return std::nullopt;
  return For.getConstantUpperBound();
}

static bool isKnownIndexInHalfOpenRange(Value Index, int64_t Upper) {
  if (ShapedType::isDynamic(Upper) || Upper <= 0)
    return false;
  if (std::optional<int64_t> Constant = constantIndexValue(Index))
    return *Constant >= 0 && *Constant < Upper;

  auto AffineFor = dyn_cast_or_null<affine::AffineForOp>(
      Index.getParentBlock() ? Index.getParentBlock()->getParentOp()
                             : nullptr);
  if (AffineFor && AffineFor.getInductionVar() == Index) {
    std::optional<int64_t> Lower = constantAffineForLowerBound(AffineFor);
    std::optional<int64_t> UpperBound =
        constantAffineForUpperBound(AffineFor);
    return Lower && UpperBound && *Lower >= 0 && *UpperBound <= Upper;
  }

  auto ScfFor = dyn_cast_or_null<scf::ForOp>(
      Index.getParentBlock() ? Index.getParentBlock()->getParentOp()
                             : nullptr);
  if (ScfFor && ScfFor.getInductionVar() == Index) {
    std::optional<int64_t> Lower = constantIndexValue(ScfFor.getLowerBound());
    std::optional<int64_t> UpperBound =
        constantIndexValue(ScfFor.getUpperBound());
    return Lower && UpperBound && *Lower >= 0 && *UpperBound <= Upper;
  }

  return false;
}

static std::optional<std::pair<int64_t, int64_t>>
knownIndexClosedRange(Value Index) {
  if (std::optional<int64_t> Constant = constantIndexValue(Index))
    return std::make_pair(*Constant, *Constant);

  auto AffineFor = dyn_cast_or_null<affine::AffineForOp>(
      Index.getParentBlock() ? Index.getParentBlock()->getParentOp()
                             : nullptr);
  if (AffineFor && AffineFor.getInductionVar() == Index) {
    std::optional<int64_t> Lower = constantAffineForLowerBound(AffineFor);
    std::optional<int64_t> Upper = constantAffineForUpperBound(AffineFor);
    if (Lower && Upper && *Lower < *Upper)
      return std::make_pair(*Lower, *Upper - 1);
  }

  auto ScfFor = dyn_cast_or_null<scf::ForOp>(
      Index.getParentBlock() ? Index.getParentBlock()->getParentOp()
                             : nullptr);
  if (ScfFor && ScfFor.getInductionVar() == Index) {
    std::optional<int64_t> Lower = constantIndexValue(ScfFor.getLowerBound());
    std::optional<int64_t> Upper = constantIndexValue(ScfFor.getUpperBound());
    if (Lower && Upper && *Lower < *Upper)
      return std::make_pair(*Lower, *Upper - 1);
  }

  return std::nullopt;
}

static void accumulateLinearRange(int64_t Coeff, int64_t Lower, int64_t Upper,
                                  int64_t &Min, int64_t &Max) {
  if (Coeff >= 0) {
    Min += Coeff * Lower;
    Max += Coeff * Upper;
  } else {
    Min += Coeff * Upper;
    Max += Coeff * Lower;
  }
}

static std::optional<std::pair<int64_t, int64_t>>
linearExprClosedRange(AffineExpr Expr, ArrayRef<int64_t> Shape,
                      ArrayRef<Value> Symbols) {
  SmallVector<int64_t, 4> DimCoeffs(Shape.size());
  SmallVector<int64_t, 4> SymbolCoeffs(Symbols.size());
  int64_t Constant = 0;
  if (!collectLinearFull(Expr, DimCoeffs, SymbolCoeffs, Constant))
    return std::nullopt;

  int64_t Min = Constant;
  int64_t Max = Constant;
  for (auto It : llvm::enumerate(DimCoeffs)) {
    int64_t Extent = Shape[It.index()];
    if (ShapedType::isDynamic(Extent) || Extent <= 0)
      return std::nullopt;
    accumulateLinearRange(It.value(), 0, Extent - 1, Min, Max);
  }
  for (auto It : llvm::enumerate(SymbolCoeffs)) {
    std::optional<std::pair<int64_t, int64_t>> Range =
        knownIndexClosedRange(Symbols[It.index()]);
    if (!Range)
      return std::nullopt;
    accumulateLinearRange(It.value(), Range->first, Range->second, Min, Max);
  }
  return std::make_pair(Min, Max);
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

static Value splatTo(OpBuilder &Builder, Location Loc, Value Scalar,
                     RankedTensorType ResultTy) {
  if (Scalar.getType() == ResultTy)
    return Scalar;
  return Builder.create<tile::SplatOp>(Loc, ResultTy, Scalar).getResult();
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

static bool executesBeforeInAncestor(Operation *Before, Operation *Nested) {
  if (!Before->getBlock() || !Nested->getBlock())
    return false;
  if (Before->getBlock() == Nested->getBlock())
    return Before->isBeforeInBlock(Nested);

  for (Operation *Ancestor = Nested->getParentOp(); Ancestor;
       Ancestor = Ancestor->getParentOp()) {
    if (Ancestor->getBlock() == Before->getBlock())
      return Before->isBeforeInBlock(Ancestor);
  }
  return false;
}

static bool isNestedIn(Operation *Nested, Operation *Scope) {
  for (Operation *Op = Nested; Op; Op = Op->getParentOp())
    if (Op == Scope)
      return true;
  return false;
}

static bool isSameOrBroadcastOf(Value Mask, Value Base) {
  if (Mask == Base)
    return true;
  if (!Mask || !Base)
    return false;
  if (auto Broadcast = Mask.getDefiningOp<tile::BroadcastOp>())
    return isSameOrBroadcastOf(Broadcast.getSrc(), Base);
  if (auto Expand = Mask.getDefiningOp<tile::ExpandDimsOp>())
    return isSameOrBroadcastOf(Expand.getSrc(), Base);
  return false;
}

static bool maskImplies(Value Mask, Value Required) {
  if (!Required)
    return true;
  if (!Mask)
    return false;
  if (isSameOrBroadcastOf(Mask, Required))
    return true;
  if (auto And = Mask.getDefiningOp<arith::AndIOp>())
    return maskImplies(And.getLhs(), Required) ||
           maskImplies(And.getRhs(), Required);
  return false;
}

static bool samePresburgerValues(const affine::FlatAffineValueConstraints &A,
                                 const affine::FlatAffineValueConstraints &B) {
  return A.getMaybeValues(presburger::VarKind::Domain)
             .equals(B.getMaybeValues(presburger::VarKind::Domain)) &&
         A.getMaybeValues(presburger::VarKind::Range)
             .equals(B.getMaybeValues(presburger::VarKind::Range)) &&
         A.getMaybeValues(presburger::VarKind::Symbol)
             .equals(B.getMaybeValues(presburger::VarKind::Symbol));
}

static bool sameRangeSet(const AccessImage &A, const AccessImage &B) {
  if (A.Base != B.Base)
    return false;
  if (!A.Proof.RangeImage.getSpace().isCompatible(
          B.Proof.RangeImage.getSpace()))
    return false;
  if (!samePresburgerValues(A.Proof.RangeImage, B.Proof.RangeImage))
    return false;
  return A.Proof.RangeImage.isEqual(B.Proof.RangeImage);
}

static FailureOr<SmallVector<int64_t, 4>>
constantAccessResults(const AccessImage &Image) {
  AffineMap Map = Image.AccessMap.getAffineMap();
  SmallVector<int64_t, 4> Results;
  Results.reserve(Map.getNumResults());
  for (AffineExpr Expr : Map.getResults()) {
    auto Constant = Expr.dyn_cast<AffineConstantExpr>();
    if (!Constant)
      return failure();
    Results.push_back(Constant.getValue());
  }
  return Results;
}

static bool sameConstantAccessImage(const AccessImage &A,
                                    const AccessImage &B) {
  if (A.Base != B.Base)
    return false;
  FailureOr<SmallVector<int64_t, 4>> AResults = constantAccessResults(A);
  FailureOr<SmallVector<int64_t, 4>> BResults = constantAccessResults(B);
  return succeeded(AResults) && succeeded(BResults) && *AResults == *BResults;
}

static bool disjointRangeSet(const AccessImage &A, const AccessImage &B) {
  if (A.Base != B.Base)
    return true;
  if (!A.Proof.RangeImage.getSpace().isCompatible(
          B.Proof.RangeImage.getSpace()))
    return false;
  if (!samePresburgerValues(A.Proof.RangeImage, B.Proof.RangeImage))
    return false;
  return A.Proof.RangeImage.intersect(B.Proof.RangeImage).isIntegerEmpty();
}

static AliasResult classifyAlias(const MemoryAccess &A,
                                 const MemoryAccess &B) {
  if (A.Image.Base != B.Image.Base)
    return AliasResult::NoAlias;
  if (sameAccessImage(A.Image, B.Image) ||
      sameConstantAccessImage(A.Image, B.Image))
    return AliasResult::MustAlias;
  if (disjointRangeSet(A.Image, B.Image))
    return AliasResult::NoAlias;
  return AliasResult::MayAlias;
}

static FailureOr<MemoryAccess> accessFor(tile::LoadOp Load,
                                         const TileAccessAnalysis &Analysis) {
  FailureOr<AccessImage> Image = Analysis.getAccessImage(*Load);
  if (failed(Image))
    return failure();
  return MemoryAccess{std::move(*Image), Load.getMask(),
                      Load.getResult().getType()};
}

static FailureOr<MemoryAccess> accessFor(tile::StoreOp Store,
                                         const TileAccessAnalysis &Analysis) {
  FailureOr<AccessImage> Image = Analysis.getAccessImage(*Store);
  if (failed(Image))
    return failure();
  return MemoryAccess{std::move(*Image), Store.getMask(),
                      Store.getValue().getType()};
}

static bool isLocalAccess(const MemoryAccess &Access) {
  return isLocalBase(Access.Image.Base);
}

static bool isEffectFreeForPromotion(Operation *Op) {
  if (isa<tile::LoadOp, tile::StoreOp>(Op))
    return true;
  if (isa<scf::WhileOp>(Op))
    return false;
  if (Op->hasTrait<OpTrait::IsTerminator>())
    return true;
  if (auto Effects = dyn_cast<MemoryEffectOpInterface>(Op))
    return Effects.hasNoEffect();
  return true;
}

static Operation *terminatorOrNull(Block &Block) {
  if (Block.empty())
    return nullptr;
  Operation *Back = &Block.back();
  return Back->hasTrait<OpTrait::IsTerminator>() ? Back : nullptr;
}

static Value zeroLike(Type Ty, Location Loc, OpBuilder &Builder) {
  if (auto Tensor = dyn_cast<RankedTensorType>(Ty)) {
    Value ScalarZero = zeroLike(Tensor.getElementType(), Loc, Builder);
    if (!ScalarZero)
      return {};
    return Builder.create<tile::SplatOp>(Loc, Tensor, ScalarZero);
  }
  auto Zero = dyn_cast_or_null<TypedAttr>(Builder.getZeroAttr(Ty));
  if (!Zero)
    return {};
  return Builder.create<arith::ConstantOp>(Loc, Ty, Zero);
}

static Value predicatedUpdate(OpBuilder &Builder, Location Loc, Value Old,
                              Value New, Value Mask) {
  if (!Mask)
    return New;
  if (!Old || Old.getType() != New.getType())
    return {};
  return Builder.create<arith::SelectOp>(Loc, Mask, New, Old).getResult();
}

static bool canReadStoredMask(Value StoreMask, Value LoadMask) {
  return maskImplies(LoadMask, StoreMask);
}

static Value mergePredicatedUpdateMask(Value OldMask, Value StoreMask) {
  if (!StoreMask || !OldMask)
    return {};
  if (maskImplies(OldMask, StoreMask))
    return StoreMask;
  if (maskImplies(StoreMask, OldMask))
    return OldMask;
  return StoreMask;
}

static int findState(ArrayRef<MemoryState> States, const MemoryAccess &Access) {
  for (auto It : llvm::enumerate(States))
    if (classifyAlias(It.value().Access, Access) == AliasResult::MustAlias)
      return static_cast<int>(It.index());
  return -1;
}

static void eraseAliasingStates(SmallVectorImpl<MemoryState> &States,
                                const MemoryAccess &Access) {
  for (unsigned I = 0; I < States.size();) {
    if (States[I].LoopCarried ||
        classifyAlias(States[I].Access, Access) == AliasResult::NoAlias) {
      ++I;
      continue;
    }
    States.erase(States.begin() + I);
  }
}

static bool hasConstantAccessExpr(const AccessImage &Image) {
  return succeeded(constantAccessResults(Image));
}

static Value scalarizeUniform(Value V, Location Loc, OpBuilder &Builder,
                              IRMapping &Cache);

static Value scalarizeUniformOperand(Value V, Location Loc, OpBuilder &Builder,
                                     IRMapping &Cache) {
  if (!isa<RankedTensorType>(V.getType()))
    return V;
  return scalarizeUniform(V, Loc, Builder, Cache);
}

static Value scalarizeUniform(Value V, Location Loc, OpBuilder &Builder,
                              IRMapping &Cache) {
  if (!isa<RankedTensorType>(V.getType()))
    return V;
  if (Value Cached = Cache.lookupOrNull(V))
    return Cached;

  Operation *Def = V.getDefiningOp();
  if (!Def || Def->getNumResults() != 1 || Def->getNumRegions() != 0)
    return {};

  if (auto Splat = dyn_cast<tile::SplatOp>(Def)) {
    Value Scalar = Splat.getSrc();
    Cache.map(V, Scalar);
    return Scalar;
  }
  if (auto Broadcast = dyn_cast<tile::BroadcastOp>(Def)) {
    Value Scalar = scalarizeUniform(Broadcast.getSrc(), Loc, Builder, Cache);
    if (Scalar)
      Cache.map(V, Scalar);
    return Scalar;
  }
  if (auto Expand = dyn_cast<tile::ExpandDimsOp>(Def)) {
    Value Scalar = scalarizeUniform(Expand.getSrc(), Loc, Builder, Cache);
    if (Scalar)
      Cache.map(V, Scalar);
    return Scalar;
  }

  auto TensorTy = dyn_cast<RankedTensorType>(V.getType());
  if (!TensorTy)
    return {};
  StringRef Dialect = Def->getName().getDialectNamespace();
  if (Dialect != arith::ArithDialect::getDialectNamespace() && Dialect != "math")
    return {};

  SmallVector<Value, 4> Operands;
  for (Value Operand : Def->getOperands()) {
    Value ScalarOperand = scalarizeUniformOperand(Operand, Loc, Builder, Cache);
    if (!ScalarOperand)
      return {};
    Operands.push_back(ScalarOperand);
  }

  OperationState State(Loc, Def->getName());
  State.addOperands(Operands);
  State.addAttributes(Def->getAttrs());
  Type ResultTy = TensorTy.getElementType();
  if (auto ShapedResult = dyn_cast<ShapedType>(Def->getResultTypes().front()))
    ResultTy = ShapedResult.getElementType();
  State.addTypes(ResultTy);
  Operation *ScalarOp = Builder.create(State);
  Value Result = ScalarOp->getResult(0);
  Cache.map(V, Result);
  return Result;
}

static Value materializeSingletonStoreValue(tile::StoreOp Store,
                                            const MemoryAccess &Access,
                                            OpBuilder &Builder) {
  if (!hasConstantAccessExpr(Access.Image))
    return {};
  if (!isa<RankedTensorType>(Store.getValue().getType()))
    return Store.getValue();

  IRMapping Cache;
  return scalarizeUniform(Store.getValue(), Store.getLoc(), Builder, Cache);
}

class MemoryPromoter {
public:
  explicit MemoryPromoter(func::FuncOp Func)
      : Func(Func), Analysis(Func.getOperation()) {}

  bool run() {
    if (Func.isExternal() || Func.getBody().empty())
      return false;

    SmallVector<MemoryState, 8> States;
    bool Changed = promoteBlockInPlace(Func.getBody().front(), States);
    eraseScheduled();
    if (Changed) {
      eraseDeadLocalStores();
      eraseDeadLocalAddressOps();
      eraseDeadLocalMakePtrs();
    }

    bool LocalForwardChanged = runLocalStoreForwardPhase();
    Changed |= LocalForwardChanged;
    if (LocalForwardChanged) {
      eraseDeadLocalStores();
      eraseDeadLocalAddressOps();
      eraseDeadLocalMakePtrs();
    }

    bool StagedChanged = runStagedLocalForwardPhase();
    Changed |= StagedChanged;
    if (StagedChanged) {
      eraseDeadLocalStores();
      eraseDeadLocalAddressOps();
      eraseDeadLocalMakePtrs();
      SmallVector<MemoryState, 8> SecondStates;
      Changed |= promoteBlockInPlace(Func.getBody().front(), SecondStates);
    }
    eraseScheduled();
    eraseDeadLocalStores();
    eraseDeadLocalAddressOps();
    eraseDeadLocalMakePtrs();
    return Changed;
  }

private:
  func::FuncOp Func;
  TileAccessAnalysis Analysis;
  SmallVector<Operation *, 32> ToErase;

  bool promoteBlockInPlace(Block &Block, SmallVectorImpl<MemoryState> &States) {
    bool Changed = false;
    for (auto It = Block.begin(); It != Block.end();) {
      Operation *Op = &*It++;
      if (auto For = dyn_cast<affine::AffineForOp>(Op)) {
        OpBuilder Builder(For);
        IRMapping Mapping;
        if (promoteAffineFor(For, Builder, Mapping, States,
                             /*EraseOriginal=*/true)) {
          Changed = true;
          continue;
        }
        invalidateTouchedStates(For.getOperation(), States);
        continue;
      }
      if (auto For = dyn_cast<scf::ForOp>(Op)) {
        OpBuilder Builder(For);
        IRMapping Mapping;
        if (promoteScfFor(For, Builder, Mapping, States,
                          /*EraseOriginal=*/true)) {
          Changed = true;
          continue;
        }
        invalidateTouchedStates(For.getOperation(), States);
        continue;
      }
      if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
        OpBuilder Builder(Store);
        Changed |= promoteStore(Store, Builder, States, Value(), Value(),
                                Store.getValue(), Store.getMask(),
                                /*EraseOriginal=*/true);
        continue;
      }
      if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
        if (Value Replacement = valueForLoad(Load, States, OpBuilder(Load),
                                             IRMapping())) {
          Load.getResult().replaceAllUsesWith(Replacement);
          ToErase.push_back(Load.getOperation());
          Changed = true;
        }
        continue;
      }
      if (!isEffectFreeForPromotion(Op)) {
        invalidateTouchedStates(Op, States);
        States.clear();
      }
    }
    eraseScheduled();
    return Changed;
  }

  bool promoteStore(tile::StoreOp Store, OpBuilder &Builder,
                    SmallVectorImpl<MemoryState> &States,
                    Value MappedPtr, Value MappedMask, Value MappedValue,
                    Value OriginalMask, bool EraseOriginal) {
    FailureOr<MemoryAccess> Access = accessFor(Store, Analysis);
    if (failed(Access))
      return false;

    bool Local = isLocalAccess(*Access);

    for (MemoryState &State : States) {
      AliasResult Alias = classifyAlias(State.Access, *Access);
      if (Alias == AliasResult::NoAlias)
        continue;
      if (Alias == AliasResult::MustAlias) {
        Value Mask = OriginalMask ? MappedMask : Value();
        Value NewValue =
            predicatedUpdate(Builder, Store.getLoc(), State.Current,
                             MappedValue, Mask);
        if (!NewValue) {
          eraseAliasingStates(States, *Access);
          return false;
        }
        State.Current = NewValue;
        State.Access.Mask =
            OriginalMask ? mergePredicatedUpdateMask(State.Access.Mask,
                                                     MappedMask)
                         : Value();
        bool PromotedStore = Local || State.StoreBackAfterLoop;
        if (PromotedStore && EraseOriginal)
          ToErase.push_back(Store.getOperation());
        return PromotedStore;
      }
      eraseAliasingStates(States, *Access);
      return false;
    }

    if (!Local && !EraseOriginal)
      return false;

    if (OriginalMask && Local) {
      Value Singleton = materializeSingletonStoreValue(Store, *Access, Builder);
      if (!Singleton) {
        eraseAliasingStates(States, *Access);
        return false;
      }
      MemoryAccess SingletonAccess = *Access;
      SingletonAccess.Mask = Value();
      States.push_back(MemoryState{SingletonAccess, Singleton});
      if (Local && EraseOriginal)
        ToErase.push_back(Store.getOperation());
      return true;
    }

    States.push_back(MemoryState{*Access, MappedValue});
    if (Local && EraseOriginal)
      ToErase.push_back(Store.getOperation());
    return Local;
  }

  Value valueForLoad(tile::LoadOp Load, ArrayRef<MemoryState> States,
                     OpBuilder Builder, IRMapping Mapping) {
    FailureOr<MemoryAccess> Access = accessFor(Load, Analysis);
    if (failed(Access))
      return {};

    for (const MemoryState &State : llvm::reverse(States)) {
      AliasResult Alias = classifyAlias(State.Access, *Access);
      if (Alias == AliasResult::NoAlias)
        continue;
      if (!canReadStoredMask(State.Access.Mask, Access->Mask))
        return {};
      if (Value Result = materializeRead(State, *Access, Load, Builder, Mapping))
        return Result;
      if (Alias == AliasResult::MayAlias)
        return {};
      return {};
    }
    return {};
  }

  Value materializeRead(const MemoryState &State, const MemoryAccess &LoadAccess,
                        tile::LoadOp Load, OpBuilder &Builder,
                        IRMapping &Mapping) {
    Value Current = State.Current;
    if (Current.getType() == Load.getType() &&
        (sameAccessImage(State.Access.Image, LoadAccess.Image) ||
         sameConstantAccessImage(State.Access.Image, LoadAccess.Image) ||
         sameRangeSet(State.Access.Image, LoadAccess.Image)))
      return Current;

    if (!isa<RankedTensorType>(Current.getType())) {
      if (Current.getType() == Load.getType() &&
          (sameConstantAccessImage(State.Access.Image, LoadAccess.Image) ||
           sameRangeSet(State.Access.Image, LoadAccess.Image)))
        return Current;
      if (auto LoadTensor = dyn_cast<RankedTensorType>(Load.getType())) {
        if (LoadTensor.getElementType() == Current.getType() &&
            (sameConstantAccessImage(State.Access.Image, LoadAccess.Image) ||
             sameRangeSet(State.Access.Image, LoadAccess.Image)))
          return Builder.create<tile::SplatOp>(Load.getLoc(), Load.getType(),
                                               Current);
      }
      return {};
    }

    if (sameRangeSet(State.Access.Image, LoadAccess.Image))
      return adaptValueToType(Current, Load.getType(), Load.getLoc(), Builder);

    if (auto Order =
            matchingTransposeOrder(State.Access.Image, LoadAccess.Image)) {
      auto Transposed =
          Builder
              .create<tile::TransOp>(Load.getLoc(), Load.getType(), Current,
                                     Builder.getDenseI32ArrayAttr(*Order))
              .getResult();
      return adaptValueToType(Transposed, Load.getType(), Load.getLoc(),
                              Builder);
    }

    return materializeProjectedRead(State, LoadAccess, Load, Builder, Mapping);
  }

  Value adaptValueToType(Value Input, Type ResultType, Location Loc,
                         OpBuilder &Builder) {
    if (!Input || Input.getType() == ResultType)
      return Input;

    auto InputTensor = dyn_cast<RankedTensorType>(Input.getType());
    auto ResultTensor = dyn_cast<RankedTensorType>(ResultType);
    if (!InputTensor || !ResultTensor ||
        InputTensor.getElementType() != ResultTensor.getElementType())
      return {};

    int64_t InputElements = staticNumElements(InputTensor.getShape());
    int64_t ResultElements = staticNumElements(ResultTensor.getShape());
    if (InputElements == ShapedType::kDynamic ||
        InputElements != ResultElements)
      return {};

    return Builder.create<tile::ReshapeOp>(
        Loc, ResultType, Input,
        /*allow_reorder=*/false, /*efficient_layout=*/false);
  }

  Value materializeProjectedRead(const MemoryState &State,
                                 const MemoryAccess &LoadAccess,
                                 tile::LoadOp Load, OpBuilder &Builder,
                                 IRMapping &Mapping) {
    auto StateTensor = dyn_cast<RankedTensorType>(State.Current.getType());
    auto LoadTensor = dyn_cast<RankedTensorType>(Load.getType());
    if (!StateTensor || !LoadTensor ||
        StateTensor.getElementType() != LoadTensor.getElementType() ||
        State.Access.Image.Base != LoadAccess.Image.Base ||
        State.Access.Image.Shape != LoadAccess.Image.Shape)
      return {};

    unsigned Rank = State.Access.Image.Shape.size();
    if (Rank == 0 || StateTensor.getRank() != static_cast<int64_t>(Rank) ||
        LoadTensor.getRank() != static_cast<int64_t>(Rank))
      return {};

    AffineMap StoreMap = State.Access.Image.AccessMap.getAffineMap();
    AffineMap LoadMap = LoadAccess.Image.AccessMap.getAffineMap();
    if (StoreMap.getNumResults() != 1 || LoadMap.getNumResults() != 1 ||
        StoreMap.getNumSymbols() != 0 || LoadMap.getNumSymbols() == 0)
      return {};

    MLIRContext *Context = Builder.getContext();
    for (unsigned ProjectAxis = 0; ProjectAxis < Rank; ++ProjectAxis) {
      SmallVector<int32_t, 4> Order;
      for (unsigned Axis = 0; Axis < Rank; ++Axis)
        if (Axis != ProjectAxis)
          Order.push_back(static_cast<int32_t>(Axis));
      Order.push_back(static_cast<int32_t>(ProjectAxis));

      SmallVector<AffineExpr, 4> DimReplacements;
      for (unsigned Dim = 0; Dim < Rank; ++Dim) {
        DimReplacements.push_back(Dim == ProjectAxis
                                      ? AffineExpr()
                                      : getAffineDimExpr(Dim, Context));
      }

      for (unsigned Symbol = 0; Symbol < LoadMap.getNumSymbols(); ++Symbol) {
        DimReplacements[ProjectAxis] = getAffineSymbolExpr(Symbol, Context);
        AffineExpr ProjectedExpr = simplifyAffineExpr(
            StoreMap.getResult(0).replaceDims(DimReplacements), Rank,
            LoadMap.getNumSymbols());
        if (ProjectedExpr != LoadMap.getResult(0))
          continue;

        Value Source = State.Current;
        SmallVector<int64_t, 4> SourceShape(StateTensor.getShape().begin(),
                                            StateTensor.getShape().end());
        bool IdentityOrder = true;
        for (auto It : llvm::enumerate(Order))
          IdentityOrder &= static_cast<int32_t>(It.index()) == It.value();
        if (!IdentityOrder) {
          SmallVector<int64_t, 4> TransposedShape;
          for (int32_t Axis : Order)
            TransposedShape.push_back(StateTensor.getShape()[Axis]);
          auto TransposedType = RankedTensorType::get(
              TransposedShape, StateTensor.getElementType());
          Source = Builder.create<tile::TransOp>(
              Load.getLoc(), TransposedType, Source,
              Builder.getDenseI32ArrayAttr(Order));
          SourceShape = std::move(TransposedShape);
        }

        Value Index = Mapping.lookupOrDefault(
            LoadAccess.Image.AccessMap.getOperands()[Symbol]);
        SmallVector<int64_t, 4> ExtractShape(SourceShape.begin(),
                                             SourceShape.end() - 1);
        if (!isKnownIndexInHalfOpenRange(Index, SourceShape.back()))
          continue;
        auto ExtractType =
            RankedTensorType::get(ExtractShape, StateTensor.getElementType());
        Value Extract = Builder.create<tile::ExtractOp>(
            Load.getLoc(), ExtractType, Source, ValueRange(Index));

        SmallVector<int64_t, 4> ExpandedShape(LoadTensor.getShape().begin(),
                                              LoadTensor.getShape().end());
        ExpandedShape[ProjectAxis] = 1;
        auto ExpandedType =
            RankedTensorType::get(ExpandedShape, StateTensor.getElementType());
        Value Expanded = Builder.create<tile::ExpandDimsOp>(
            Load.getLoc(), ExpandedType, Extract,
            static_cast<int32_t>(ProjectAxis));
        return Builder.create<tile::BroadcastOp>(Load.getLoc(), Load.getType(),
                                                 Expanded);
      }
    }
    return {};
  }

  void collectTouchedLocalBases(Operation *Scope, llvm::SetVector<Value> &Bases) {
    Scope->walk([&](Operation *Op) {
      FailureOr<AccessImage> Image = failure();
      if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
        Image = Analysis.getAccessImage(*Load);
        if (failed(Image)) {
          if (tile::MakePtrOp Base = localMakePtrBase(Load.getPtr()))
            Bases.insert(Base.getResult());
        }
      } else if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
        Image = Analysis.getAccessImage(*Store);
        if (failed(Image)) {
          if (tile::MakePtrOp Base = localMakePtrBase(Store.getPtr()))
            Bases.insert(Base.getResult());
        }
      } else {
        return;
      }
      if (succeeded(Image) && isLocalBase(Image->Base))
        Bases.insert(Image->Base);
    });
  }

  void collectReadLocalBases(Operation *Scope, llvm::SetVector<Value> &Bases) {
    Scope->walk([&](tile::LoadOp Load) {
      FailureOr<AccessImage> Image = Analysis.getAccessImage(*Load);
      if (succeeded(Image) && isLocalBase(Image->Base)) {
        Bases.insert(Image->Base);
        return;
      }
      if (failed(Image)) {
        if (tile::MakePtrOp Base = localMakePtrBase(Load.getPtr()))
          Bases.insert(Base.getResult());
      }
    });
  }

  void collectWrittenLocalBases(Operation *Scope, llvm::SetVector<Value> &Bases) {
    Scope->walk([&](tile::StoreOp Store) {
      FailureOr<AccessImage> Image = Analysis.getAccessImage(*Store);
      if (succeeded(Image) && isLocalBase(Image->Base)) {
        Bases.insert(Image->Base);
        return;
      }
      if (failed(Image)) {
        if (tile::MakePtrOp Base = localMakePtrBase(Store.getPtr()))
          Bases.insert(Base.getResult());
      }
    });
  }

  SmallVector<unsigned, 4>
  carriedStateIndices(Operation *Loop, ArrayRef<MemoryState> States) {
    llvm::SetVector<Value> Bases;
    collectWrittenLocalBases(Loop, Bases);
    SmallVector<unsigned, 4> Result;
    for (auto It : llvm::enumerate(States)) {
      if (It.value().StoreBackAfterLoop) {
        Result.push_back(It.index());
        continue;
      }
      if (Bases.contains(It.value().Access.Image.Base))
        Result.push_back(It.index());
    }
    return Result;
  }

  bool hasLocalAccessOutside(Operation *Scope, Value Base) {
    bool Found = false;
    Func.walk([&](Operation *Op) {
      if (Found || isNestedIn(Op, Scope))
        return;
      FailureOr<AccessImage> Image = failure();
      if (auto Load = dyn_cast<tile::LoadOp>(Op))
        Image = Analysis.getAccessImage(*Load);
      else if (auto Store = dyn_cast<tile::StoreOp>(Op))
        Image = Analysis.getAccessImage(*Store);
      else
        return;
      Found = succeeded(Image) && Image->Base == Base;
    });
    return Found;
  }

  bool loopWritesOnlyCarriedOrPrivateLocalState(
      Operation *Loop, ArrayRef<MemoryState> States) {
    llvm::SetVector<Value> WrittenBases;
    collectWrittenLocalBases(Loop, WrittenBases);
    for (Value Base : WrittenBases) {
      bool IsCarried = llvm::any_of(States, [&](const MemoryState &State) {
        return State.Access.Image.Base == Base;
      });
      if (!IsCarried && hasLocalAccessOutside(Loop, Base))
        return false;
    }
    return true;
  }

  bool isInNestedLoop(Operation *Op, Operation *Loop) {
    for (Operation *Parent = Op->getParentOp(); Parent && Parent != Loop;
         Parent = Parent->getParentOp())
      if (isa<affine::AffineForOp, scf::ForOp>(Parent))
        return true;
    return false;
  }

  bool dependsOnLoopBodyArgument(Value V, Operation *Loop,
                                 llvm::SmallPtrSetImpl<Value> &Visiting) {
    if (!V || !Visiting.insert(V).second)
      return false;
    if (auto Arg = dyn_cast<BlockArgument>(V)) {
      Operation *Owner = Arg.getOwner()->getParentOp();
      return Owner && isNestedIn(Owner, Loop);
    }

    Operation *Def = V.getDefiningOp();
    if (!Def || !isNestedIn(Def, Loop))
      return false;
    return llvm::any_of(Def->getOperands(), [&](Value Operand) {
      return dependsOnLoopBodyArgument(Operand, Loop, Visiting);
    });
  }

  bool dependsOnLoopBodyArgument(Value V, Operation *Loop) {
    llvm::SmallPtrSet<Value, 16> Visiting;
    return dependsOnLoopBodyArgument(V, Loop, Visiting);
  }

  Value cloneInvariantValue(Value V, Operation *Loop, OpBuilder &Builder,
                            IRMapping &OuterMapping, IRMapping &Cache) {
    if (!V)
      return {};
    if (auto Arg = dyn_cast<BlockArgument>(V)) {
      Operation *Owner = Arg.getOwner()->getParentOp();
      if (Owner && isNestedIn(Owner, Loop))
        return {};
    }
    if (!isNestedIn(V.getDefiningOp(), Loop))
      return OuterMapping.lookupOrDefault(V);
    if (Value Existing = Cache.lookupOrNull(V))
      return Existing;
    if (dependsOnLoopBodyArgument(V, Loop))
      return {};

    Operation *Def = V.getDefiningOp();
    if (!Def || Def->getNumResults() != 1 || Def->getNumRegions() != 0 ||
        isa<tile::LoadOp, tile::StoreOp>(Def))
      return {};

    StringRef Dialect = Def->getName().getDialectNamespace();
    if (Dialect != tile::TileDialect::getDialectNamespace() &&
        Dialect != arith::ArithDialect::getDialectNamespace() &&
        Dialect != "math")
      return {};

    IRMapping Mapping;
    for (Value Operand : Def->getOperands()) {
      Value Cloned = cloneInvariantValue(Operand, Loop, Builder, OuterMapping,
                                         Cache);
      if (!Cloned)
        return {};
      Mapping.map(Operand, Cloned);
    }

    Operation *Cloned = Builder.clone(*Def, Mapping);
    Value Result = Cloned->getResult(0);
    Cache.map(V, Result);
    return Result;
  }

  bool hasUnsafeAliasingStore(Operation *Loop, const MemoryAccess &Access,
                              bool &HasMustAliasStore) {
    bool Unsafe = false;
    Loop->walk([&](tile::StoreOp Store) {
      if (Unsafe || isInNestedLoop(Store.getOperation(), Loop))
        return;
      FailureOr<MemoryAccess> StoreAccess = accessFor(Store, Analysis);
      if (failed(StoreAccess)) {
        Unsafe = true;
        return;
      }
      AliasResult Alias = classifyAlias(*StoreAccess, Access);
      if (Alias == AliasResult::NoAlias)
        return;
      if (Alias == AliasResult::MayAlias) {
        Unsafe = true;
        return;
      }
      if (!canReadStoredMask(StoreAccess->Mask, Access.Mask) ||
          !canReadStoredMask(Access.Mask, StoreAccess->Mask)) {
        Unsafe = true;
        return;
      }
      HasMustAliasStore = true;
    });
    return Unsafe;
  }

  void seedLoopEntryStates(Operation *Loop, OpBuilder &Builder,
                           IRMapping &OuterMapping,
                           SmallVectorImpl<MemoryState> &States) {
    bool HasNestedLoop = false;
    Loop->walk([&](Operation *Op) {
      if (Op != Loop && isa<affine::AffineForOp, scf::ForOp>(Op))
        HasNestedLoop = true;
    });
    if (HasNestedLoop)
      return;

    SmallVector<tile::LoadOp, 8> Loads;
    Loop->walk([&](tile::LoadOp Load) {
      if (!isInNestedLoop(Load.getOperation(), Loop))
        Loads.push_back(Load);
    });

    IRMapping CloneCache;
    for (tile::LoadOp Load : Loads) {
      if (Load.getOther() || dependsOnLoopBodyArgument(Load.getPtr(), Loop) ||
          (Load.getMask() && dependsOnLoopBodyArgument(Load.getMask(), Loop)))
        continue;

      FailureOr<MemoryAccess> Access = accessFor(Load, Analysis);
      if (failed(Access) || isLocalAccess(*Access) ||
          findState(States, *Access) >= 0)
        continue;

      bool HasMustAliasStore = false;
      if (hasUnsafeAliasingStore(Loop, *Access, HasMustAliasStore))
        continue;

      Value Ptr =
          cloneInvariantValue(Load.getPtr(), Loop, Builder, OuterMapping,
                              CloneCache);
      Value Mask = Load.getMask()
                       ? cloneInvariantValue(Load.getMask(), Loop, Builder,
                                             OuterMapping, CloneCache)
                       : Value();
      if (!Ptr || (Load.getMask() && !Mask))
        continue;

      auto Preload = Builder.create<tile::LoadOp>(
          Load.getLoc(), Load.getResult().getType(), Ptr, Mask, Value(),
          Load.getCache(), Load.getEvict(), Load.getIsVolatile());
      Access->Mask = Load.getMask();
      States.push_back(MemoryState{*Access, Preload.getResult(),
                                   HasMustAliasStore, Ptr, Mask,
                                   /*LoopCarried=*/false});
    }
  }

  bool promoteAffineFor(affine::AffineForOp For, OpBuilder &Builder,
                        IRMapping &OuterMapping,
                        SmallVectorImpl<MemoryState> &States,
                        bool EraseOriginal) {
    if (!loopWritesOnlyCarriedOrPrivateLocalState(For.getOperation(), States))
      return false;

    llvm::SetVector<Value> WrittenBases;
    collectWrittenLocalBases(For.getOperation(), WrittenBases);
    size_t StateCount = States.size();
    seedLoopEntryStates(For.getOperation(), Builder, OuterMapping, States);

    SmallVector<unsigned, 4> Carried = carriedStateIndices(For, States);
    SmallVector<Value, 4> Inits;
    for (Value Init : For.getInits())
      Inits.push_back(OuterMapping.lookupOrDefault(Init));
    for (unsigned Index : Carried)
      Inits.push_back(States[Index].Current);

    SmallVector<Value, 4> LowerOperands;
    for (Value Operand : For.getLowerBoundOperands())
      LowerOperands.push_back(OuterMapping.lookupOrDefault(Operand));
    SmallVector<Value, 4> UpperOperands;
    for (Value Operand : For.getUpperBoundOperands())
      UpperOperands.push_back(OuterMapping.lookupOrDefault(Operand));

    auto NewFor = Builder.create<affine::AffineForOp>(
        For.getLoc(), LowerOperands, For.getLowerBoundMap(), UpperOperands,
        For.getUpperBoundMap(), For.getStep(), Inits);

    SmallVector<MemoryState, 8> BodyStates(States.begin(), States.end());
    for (unsigned Index : Carried)
      BodyStates[Index].LoopCarried = true;
    IRMapping BodyMapping = OuterMapping;
    mapLoopBody(For.getBody(), NewFor.getBody(), NewFor.getInductionVar(),
                NewFor.getRegionIterArgs(), For.getRegionIterArgs().size(),
                Carried, BodyStates, BodyMapping);

    finishLoopBody(For.getBody(), NewFor.getBody(), BodyMapping, BodyStates,
                   Carried);

    llvm::SetVector<Value> ReadBases;
    collectReadLocalBases(NewFor.getOperation(), ReadBases);
    for (Value Base : ReadBases) {
      if (WrittenBases.contains(Base)) {
        NewFor.erase();
        States.resize(StateCount);
        return false;
      }
    }
    cancelScheduledStoresForBases(ReadBases);

    for (auto It : llvm::enumerate(For.getResults()))
      OuterMapping.map(It.value(), NewFor.getResult(It.index()));
    unsigned StateOffset = For.getNumResults();
    for (auto It : llvm::enumerate(Carried))
      States[It.value()].Current = NewFor.getResult(StateOffset + It.index());
    storeBackLoopCarriedStates(Builder, NewFor.getOperation(), Carried,
                               States);

    if (EraseOriginal) {
      For.replaceAllUsesWith(
          NewFor.getResults().take_front(For.getNumResults()));
      For.erase();
    }
    return true;
  }

  bool promoteScfFor(scf::ForOp For, OpBuilder &Builder, IRMapping &OuterMapping,
                     SmallVectorImpl<MemoryState> &States, bool EraseOriginal) {
    if (!loopWritesOnlyCarriedOrPrivateLocalState(For.getOperation(), States))
      return false;

    llvm::SetVector<Value> WrittenBases;
    collectWrittenLocalBases(For.getOperation(), WrittenBases);
    size_t StateCount = States.size();
    seedLoopEntryStates(For.getOperation(), Builder, OuterMapping, States);

    SmallVector<unsigned, 4> Carried = carriedStateIndices(For, States);
    SmallVector<Value, 4> Inits;
    for (Value Init : For.getInitArgs())
      Inits.push_back(OuterMapping.lookupOrDefault(Init));
    for (unsigned Index : Carried)
      Inits.push_back(States[Index].Current);

    auto NewFor = Builder.create<scf::ForOp>(
        For.getLoc(), OuterMapping.lookupOrDefault(For.getLowerBound()),
        OuterMapping.lookupOrDefault(For.getUpperBound()),
        OuterMapping.lookupOrDefault(For.getStep()), Inits);

    SmallVector<MemoryState, 8> BodyStates(States.begin(), States.end());
    for (unsigned Index : Carried)
      BodyStates[Index].LoopCarried = true;
    IRMapping BodyMapping = OuterMapping;
    mapLoopBody(For.getBody(), NewFor.getBody(), NewFor.getInductionVar(),
                NewFor.getRegionIterArgs(), For.getRegionIterArgs().size(),
                Carried, BodyStates, BodyMapping);

    finishLoopBody(For.getBody(), NewFor.getBody(), BodyMapping, BodyStates,
                   Carried);

    llvm::SetVector<Value> ReadBases;
    collectReadLocalBases(NewFor.getOperation(), ReadBases);
    for (Value Base : ReadBases) {
      if (WrittenBases.contains(Base)) {
        NewFor.erase();
        States.resize(StateCount);
        return false;
      }
    }
    cancelScheduledStoresForBases(ReadBases);

    for (auto It : llvm::enumerate(For.getResults()))
      OuterMapping.map(It.value(), NewFor.getResult(It.index()));
    unsigned StateOffset = For.getNumResults();
    for (auto It : llvm::enumerate(Carried))
      States[It.value()].Current = NewFor.getResult(StateOffset + It.index());
    storeBackLoopCarriedStates(Builder, NewFor.getOperation(), Carried,
                               States);

    if (EraseOriginal) {
      For.replaceAllUsesWith(
          NewFor.getResults().take_front(For.getNumResults()));
      For.erase();
    }
    return true;
  }

  void storeBackLoopCarriedStates(OpBuilder &Builder, Operation *NewLoop,
                                  ArrayRef<unsigned> Carried,
                                  SmallVectorImpl<MemoryState> &States) {
    OpBuilder::InsertionGuard Guard(Builder);
    Builder.setInsertionPointAfter(NewLoop);
    for (unsigned Index : Carried) {
      MemoryState &State = States[Index];
      if (!State.StoreBackAfterLoop)
        continue;
      Builder.create<tile::StoreOp>(NewLoop->getLoc(), State.StoreBackPtr,
                                    State.Current, State.StoreBackMask,
                                    tile::CacheModifier::NONE,
                                    tile::EvictionPolicy::NORMAL);
      State.StoreBackAfterLoop = false;
      State.StoreBackPtr = {};
      State.StoreBackMask = {};
    }
  }

  void mapLoopBody(Block *OldBody, Block *NewBody, Value NewIV,
                   Block::BlockArgListType NewIterArgs, unsigned OldIterArgCount,
                   ArrayRef<unsigned> Carried,
                   SmallVectorImpl<MemoryState> &BodyStates,
                   IRMapping &BodyMapping) {
    BodyMapping.map(OldBody->getArgument(0), NewIV);
    for (unsigned I = 0; I < OldIterArgCount; ++I)
      BodyMapping.map(OldBody->getArgument(I + 1), NewIterArgs[I]);
    for (auto It : llvm::enumerate(Carried)) {
      unsigned StateIndex = It.value();
      Value IterArg = NewIterArgs[OldIterArgCount + It.index()];
      BodyStates[StateIndex].Current = IterArg;
    }

    Operation *Term = terminatorOrNull(*NewBody);
    OpBuilder BodyBuilder(NewBody, Term ? Term->getIterator() : NewBody->end());
    clonePromotedBlock(*OldBody, BodyBuilder, BodyMapping, BodyStates);
  }

  void clonePromotedBlock(Block &OldBody, OpBuilder &Builder, IRMapping &Mapping,
                          SmallVectorImpl<MemoryState> &States) {
    Operation *OldTerm = terminatorOrNull(OldBody);
    auto End = OldTerm ? OldTerm->getIterator() : OldBody.end();
    for (auto It = OldBody.begin(); It != End;) {
      Operation &Op = *It++;
      if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
        if (Value Replacement = valueForLoad(Load, States, Builder, Mapping)) {
          Mapping.map(Load.getResult(), Replacement);
          continue;
        }
      }
      if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
        Value Ptr = Mapping.lookupOrDefault(Store.getPtr());
        Value Mask =
            Store.getMask() ? Mapping.lookupOrDefault(Store.getMask()) : Value();
        Value Stored = Mapping.lookupOrDefault(Store.getValue());
        if (promoteStore(Store, Builder, States, Ptr, Mask, Stored, Store.getMask(),
                         /*EraseOriginal=*/false))
          continue;
      }
      if (auto For = dyn_cast<affine::AffineForOp>(Op)) {
        if (promoteAffineFor(For, Builder, Mapping, States,
                             /*EraseOriginal=*/false))
          continue;
        invalidateTouchedStates(For.getOperation(), States);
      }
      if (auto For = dyn_cast<scf::ForOp>(Op)) {
        if (promoteScfFor(For, Builder, Mapping, States,
                          /*EraseOriginal=*/false))
          continue;
        invalidateTouchedStates(For.getOperation(), States);
      }
      Operation *Cloned = Builder.clone(Op, Mapping);
      for (auto It : llvm::zip_equal(Op.getResults(), Cloned->getResults()))
        Mapping.map(std::get<0>(It), std::get<1>(It));
      if (auto ClonedStore = dyn_cast<tile::StoreOp>(Cloned)) {
        FailureOr<MemoryAccess> Access = accessFor(ClonedStore, Analysis);
        if (succeeded(Access) && !isLocalAccess(*Access))
          (void)promoteStore(ClonedStore, Builder, States,
                             ClonedStore.getPtr(), ClonedStore.getMask(),
                             ClonedStore.getValue(), ClonedStore.getMask(),
                             /*EraseOriginal=*/true);
      }
      if (!isEffectFreeForPromotion(&Op)) {
        invalidateTouchedStates(&Op, States);
        States.clear();
      }
    }
  }

  void finishLoopBody(Block *OldBody, Block *NewBody, IRMapping &Mapping,
                      ArrayRef<MemoryState> BodyStates,
                      ArrayRef<unsigned> Carried) {
    Operation *OldTerm = terminatorOrNull(*OldBody);
    Operation *NewTerm = terminatorOrNull(*NewBody);
    OpBuilder YieldBuilder(NewBody,
                           NewTerm ? NewTerm->getIterator() : NewBody->end());

    SmallVector<Value, 4> YieldValues;
    if (auto Yield = dyn_cast_or_null<affine::AffineYieldOp>(OldTerm)) {
      for (Value Operand : Yield.getOperands())
        YieldValues.push_back(Mapping.lookupOrDefault(Operand));
    } else if (auto Yield = dyn_cast_or_null<scf::YieldOp>(OldTerm)) {
      for (Value Operand : Yield.getOperands())
        YieldValues.push_back(Mapping.lookupOrDefault(Operand));
    }
    for (unsigned Index : Carried)
      YieldValues.push_back(BodyStates[Index].Current);

    Location Loc = OldTerm ? OldTerm->getLoc() : NewBody->getParentOp()->getLoc();
    if (isa<affine::AffineForOp>(NewBody->getParentOp()))
      YieldBuilder.create<affine::AffineYieldOp>(Loc, YieldValues);
    else
      YieldBuilder.create<scf::YieldOp>(Loc, YieldValues);
    if (NewTerm)
      NewTerm->erase();
  }

  void invalidateTouchedStates(Operation *Op,
                               SmallVectorImpl<MemoryState> &States) {
    llvm::SetVector<Value> Bases;
    collectTouchedLocalBases(Op, Bases);
    cancelScheduledStoresForBases(Bases);
    for (unsigned I = 0; I < States.size();) {
      if (!States[I].LoopCarried && Bases.contains(States[I].Access.Image.Base)) {
        States.erase(States.begin() + I);
        continue;
      }
      ++I;
    }
  }

  void cancelScheduledStoresForBases(const llvm::SetVector<Value> &Bases) {
    for (unsigned I = 0; I < ToErase.size();) {
      auto Store = dyn_cast_or_null<tile::StoreOp>(ToErase[I]);
      if (!Store) {
        ++I;
        continue;
      }
      FailureOr<AccessImage> Image = Analysis.getAccessImage(*Store);
      if (succeeded(Image) && Bases.contains(Image->Base)) {
        ToErase.erase(ToErase.begin() + I);
        continue;
      }
      ++I;
    }
  }

  void eraseScheduled() {
    for (Operation *Op : llvm::reverse(ToErase))
      if (Op && Op->getBlock())
        Op->erase();
    ToErase.clear();
  }

  std::optional<StagedLocalStore> buildStagedLocalStore(tile::StoreOp Store) {
    auto Producer = Store.getValue().getDefiningOp<tile::LoadOp>();
    if (!Producer || Producer.getOther())
      return std::nullopt;

    FailureOr<PointerExprImage> LocalImage =
        analyzePointerExpr(Store.getPtr());
    FailureOr<PointerExprImage> GlobalImage =
        analyzePointerExpr(Producer.getPtr());
    if (failed(LocalImage) || failed(GlobalImage))
      return std::nullopt;
    if (!localMakePtrBase(LocalImage->Base) ||
        localMakePtrBase(GlobalImage->Base))
      return std::nullopt;

    TileExprImage Local{LocalImage->Expr, LocalImage->Shape,
                        std::move(LocalImage->Symbols)};
    TileExprImage Global{GlobalImage->Expr, GlobalImage->Shape,
                         std::move(GlobalImage->Symbols)};
    if (Local.Shape != Global.Shape || Local.Shape.empty())
      return std::nullopt;

    SmallVector<int64_t, 4> DimCoeffs(Local.Shape.size());
    SmallVector<int64_t, 4> SymbolCoeffs(Local.Symbols.size());
    int64_t Constant = 0;
    if (!collectLinearFull(Local.Expr, DimCoeffs, SymbolCoeffs, Constant))
      return std::nullopt;

    SmallVector<int64_t, 4> Strides;
    Strides.reserve(Local.Shape.size());
    for (auto It : llvm::enumerate(Local.Shape)) {
      int64_t Extent = It.value();
      int64_t DimStride = DimCoeffs[It.index()];
      if (ShapedType::isDynamic(Extent) || Extent <= 0 || DimStride <= 0)
        return std::nullopt;
      Strides.push_back(DimStride);
    }

    SmallVector<int64_t, 4> ZeroDimCoeffs(Local.Shape.size(), 0);
    AffineExpr LocalBase =
        buildLinearExpr(ZeroDimCoeffs, SymbolCoeffs, Constant,
                        Local.Expr.getContext());
    LocalBase = simplifyAffineExpr(LocalBase, Local.Shape.size(),
                                   Local.Symbols.size());

    return StagedLocalStore{Store,
                            Producer,
                            GlobalImage->Base,
                            Global.Expr,
                            std::move(Global.Symbols),
                            LocalBase,
                            std::move(Local.Symbols),
                            std::move(Local.Shape),
                            std::move(Strides)};
  }

  Value buildStagedForwardOffset(OpBuilder &Builder, Location Loc,
                                 const StagedLocalStore &Store,
                                 const TileExprImage &LoadLocal) {
    SmallVector<Value, 4> Symbols = Store.LocalSymbols;
    appendUnique(Symbols, LoadLocal.Symbols);
    appendUnique(Symbols, Store.GlobalSymbols);

    AffineExpr LocalBase =
        remapSymbols(Store.LocalBaseExpr, Store.LocalSymbols, Symbols);
    AffineExpr LoadExpr =
        remapSymbols(LoadLocal.Expr, LoadLocal.Symbols, Symbols);
    AffineExpr GlobalExpr =
        remapSymbols(Store.GlobalExpr, Store.GlobalSymbols, Symbols);
    if (!LocalBase || !LoadExpr || !GlobalExpr)
      return {};

    AffineExpr LocalAddress =
        simplifyAffineExpr(LoadExpr - LocalBase, LoadLocal.Shape.size(),
                           Symbols.size());
    std::optional<std::pair<int64_t, int64_t>> LocalRange =
        linearExprClosedRange(LocalAddress, LoadLocal.Shape, Symbols);
    if (!LocalRange)
      return {};

    int64_t MaxCoveredAddress = 0;
    for (auto It : llvm::enumerate(Store.LocalShape))
      MaxCoveredAddress += (It.value() - 1) * Store.Strides[It.index()];
    if (LocalRange->first < 0 || LocalRange->second > MaxCoveredAddress)
      return {};

    int64_t MinStride =
        *std::min_element(Store.Strides.begin(), Store.Strides.end());
    AffineExpr Residual = getAffineConstantExpr(0, LoadLocal.Expr.getContext());
    if (MinStride > 1) {
      std::optional<int64_t> LocalBaseConstant =
          constantAffineExpr(Store.LocalBaseExpr);
      if (!LocalBaseConstant || *LocalBaseConstant != 0)
        return {};
      Residual = simplifyAffineExpr(LocalAddress % MinStride,
                                    LoadLocal.Shape.size(), Symbols.size());
    }

    SmallVector<AffineExpr, 4> Replacements;
    Replacements.reserve(Store.LocalShape.size());
    for (auto It : llvm::enumerate(Store.LocalShape)) {
      int64_t Extent = It.value();
      int64_t Stride = Store.Strides[It.index()];
      AffineExpr Coord = LocalAddress;
      if (Stride != 1)
        Coord = Coord.floorDiv(Stride);
      if (Extent != 1)
        Coord = Coord % Extent;
      Replacements.push_back(
          simplifyAffineExpr(Coord, LoadLocal.Shape.size(), Symbols.size()));
    }

    AffineExpr Remapped =
        simplifyAffineExpr(GlobalExpr.replaceDims(Replacements),
                           LoadLocal.Shape.size(), Symbols.size());
    if (MinStride > 1)
      Remapped = simplifyAffineExpr(Remapped + Residual,
                                    LoadLocal.Shape.size(), Symbols.size());
    return emitAffineExpr(Builder, Loc, Remapped, Symbols, LoadLocal.Shape);
  }

  bool forwardOneStagedLoad(tile::LoadOp Load, DominanceInfo &Dominance) {
    if (Load.getOther())
      return false;
    tile::MakePtrOp Base = localMakePtrBase(Load.getPtr());
    if (!Base)
      return false;
    tile::AddPtrOp LoadPtr = addPtr(Load.getPtr());
    if (!LoadPtr)
      return false;

    FailureOr<TileExprImage> LoadLocal = analyzeTileExpr(LoadPtr.getOffset());
    if (failed(LoadLocal))
      return false;

    SmallVector<tile::StoreOp, 8> LocalStores;
    Func.walk([&](tile::StoreOp Store) {
      if (localMakePtrBase(Store.getPtr()) == Base)
        LocalStores.push_back(Store);
    });

    for (tile::StoreOp Store : llvm::reverse(LocalStores)) {
      if (auto While = Load->getParentOfType<scf::WhileOp>())
        if (!isNestedIn(Store.getOperation(), While.getOperation()))
          continue;
      if (hasInterveningWhile(Store, Load))
        continue;
      if (!Dominance.dominates(Store.getOperation(), Load.getOperation()) &&
          !executesBeforeInAncestor(Store.getOperation(), Load.getOperation()))
        continue;
      std::optional<StagedLocalStore> ForwardStore =
          buildStagedLocalStore(Store);
      if (!ForwardStore)
        continue;
      if ((ForwardStore->Store.getMask() || ForwardStore->Producer.getMask()) &&
          !Load.getMask())
        continue;
      if (ForwardStore->Store.getMask() &&
          !canReadStoredMask(ForwardStore->Store.getMask(), Load.getMask()))
        continue;
      if (ForwardStore->Producer.getMask() &&
          !canReadStoredMask(ForwardStore->Producer.getMask(), Load.getMask()))
        continue;

      OpBuilder Builder(Load);
      Value NewOffset =
          buildStagedForwardOffset(Builder, Load.getLoc(), *ForwardStore,
                                   *LoadLocal);
      if (!NewOffset)
        continue;

      auto NewPtr = Builder.create<tile::AddPtrOp>(
          Load.getLoc(), Load.getPtr().getType(), ForwardStore->GlobalBase,
          NewOffset);
      auto NewLoad = Builder.create<tile::LoadOp>(
          Load.getLoc(), Load.getResult().getType(), NewPtr.getResult(),
          Load.getMask(), Value(), ForwardStore->Producer.getCache(),
          ForwardStore->Producer.getEvict(),
          ForwardStore->Producer.getIsVolatile());
      Load.getResult().replaceAllUsesWith(NewLoad.getResult());
      Load.erase();
      return true;
    }
    return false;
  }

  bool hasInterveningWhile(tile::StoreOp Store, tile::LoadOp Load) {
    if (Store->getBlock() != Load->getBlock())
      return false;
    for (Operation *Op = Store->getNextNode(); Op && Op != Load.getOperation();
         Op = Op->getNextNode())
      if (isa<scf::WhileOp>(Op))
        return true;
    return false;
  }

  bool hasInterveningAliasStore(tile::StoreOp Store, tile::LoadOp Load,
                                const MemoryAccess &LoadAccess) {
    for (Operation *Op = Store->getNextNode(); Op && Op != Load.getOperation();
         Op = Op->getNextNode()) {
      bool HasAlias = false;
      Op->walk([&](tile::StoreOp NestedStore) {
        if (HasAlias)
          return;
        FailureOr<MemoryAccess> StoreAccess = accessFor(NestedStore, Analysis);
        if (succeeded(StoreAccess) &&
            classifyAlias(*StoreAccess, LoadAccess) != AliasResult::NoAlias)
          HasAlias = true;
      });
      if (HasAlias)
        return true;
    }
    return false;
  }

  bool forwardOneLocalStoreLoad(tile::LoadOp Load) {
    if (Load.getOther())
      return false;

    FailureOr<MemoryAccess> LoadAccess = accessFor(Load, Analysis);
    if (failed(LoadAccess) || !isLocalAccess(*LoadAccess))
      return false;

    SmallVector<tile::StoreOp, 8> LocalStores;
    Func.walk([&](tile::StoreOp Store) {
      FailureOr<MemoryAccess> StoreAccess = accessFor(Store, Analysis);
      if (succeeded(StoreAccess) &&
          StoreAccess->Image.Base == LoadAccess->Image.Base)
        LocalStores.push_back(Store);
    });

    for (tile::StoreOp Store : llvm::reverse(LocalStores)) {
      if (Store->getBlock() != Load->getBlock() ||
          !Store->isBeforeInBlock(Load))
        continue;

      FailureOr<MemoryAccess> StoreAccess = accessFor(Store, Analysis);
      if (failed(StoreAccess))
        return false;

      AliasResult Alias = classifyAlias(*StoreAccess, *LoadAccess);
      if (Alias == AliasResult::NoAlias)
        continue;
      if (Alias != AliasResult::MustAlias ||
          !canReadStoredMask(StoreAccess->Mask, LoadAccess->Mask))
        return false;
      if (hasInterveningAliasStore(Store, Load, *LoadAccess))
        return false;

      OpBuilder Builder(Load);
      IRMapping Mapping;
      MemoryState State{*StoreAccess, Store.getValue()};
      Value Replacement =
          materializeRead(State, *LoadAccess, Load, Builder, Mapping);
      if (!Replacement)
        return false;

      Load.getResult().replaceAllUsesWith(Replacement);
      Load.erase();
      return true;
    }
    return false;
  }

  bool runLocalStoreForwardPhase() {
    SmallVector<tile::LoadOp, 32> Loads;
    Func.walk([&](tile::LoadOp Load) {
      if (localMakePtrBase(Load.getPtr()))
        Loads.push_back(Load);
    });

    bool Changed = false;
    for (tile::LoadOp Load : Loads) {
      if (Load->getBlock())
        Changed |= forwardOneLocalStoreLoad(Load);
    }
    return Changed;
  }

  bool runStagedLocalForwardPhase() {
    SmallVector<tile::LoadOp, 32> Loads;
    Func.walk([&](tile::LoadOp Load) {
      if (localMakePtrBase(Load.getPtr()))
        Loads.push_back(Load);
    });

    bool Changed = false;
    DominanceInfo Dominance(Func);
    for (tile::LoadOp Load : Loads) {
      if (Load->getBlock())
        Changed |= forwardOneStagedLoad(Load, Dominance);
    }
    return Changed;
  }

  void eraseDeadLocalStores() {
    llvm::SmallPtrSet<Operation *, 16> BasesWithLoads;
    Func.walk([&](tile::LoadOp Load) {
      FailureOr<MemoryAccess> Access = accessFor(Load, Analysis);
      if (succeeded(Access) && isLocalAccess(*Access)) {
        BasesWithLoads.insert(Access->Image.Base.getDefiningOp());
        return;
      }
      if (tile::MakePtrOp Base = localMakePtrBase(Load.getPtr()))
        BasesWithLoads.insert(Base.getOperation());
    });

    SmallVector<tile::StoreOp, 16> Stores;
    Func.walk([&](tile::StoreOp Store) {
      FailureOr<MemoryAccess> Access = accessFor(Store, Analysis);
      if (failed(Access) || !isLocalAccess(*Access))
        return;
      if (!BasesWithLoads.contains(Access->Image.Base.getDefiningOp()))
        Stores.push_back(Store);
    });

    for (tile::StoreOp Store : llvm::reverse(Stores))
      if (Store->getBlock())
        Store.erase();
  }

  void eraseDeadLocalAddressOps() {
    bool Changed = true;
    while (Changed) {
      Changed = false;
      Func.walk([&](Operation *Op) {
        if (!isa<tile::AddPtrOp, tile::TransOp, tile::SplatOp>(Op) ||
            !Op->use_empty())
          return;
        Value Root = pointerRoot(Op->getOperand(0));
        if (!isLocalBase(Root))
          return;
        Op->erase();
        Changed = true;
      });
    }
  }

  void eraseDeadLocalMakePtrs() {
    SmallVector<tile::MakePtrOp, 8> MakePtrs;
    Func.walk([&](tile::MakePtrOp MakePtr) {
      if (MakePtr->hasAttr("tile.alloca"))
        MakePtrs.push_back(MakePtr);
    });
    for (tile::MakePtrOp MakePtr : MakePtrs)
      if (MakePtr->use_empty())
        MakePtr.erase();
  }
};

class TileLiftMem2RegPass
    : public PassWrapper<TileLiftMem2RegPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftMem2RegPass)

  StringRef getArgument() const final { return "tilelift-mem2reg"; }

  StringRef getDescription() const final {
    return "Promote Tile IR memory through alias-analysis-backed MemorySSA.";
  }

  void runOnOperation() final {
    getOperation().walk(
        [&](func::FuncOp Func) { (void)MemoryPromoter(Func).run(); });
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftMem2RegPass() {
  return std::make_unique<TileLiftMem2RegPass>();
}

} // namespace tile_lift
