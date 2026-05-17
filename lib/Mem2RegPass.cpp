#include "TileLift/Passes.h"

#include "TileLift/AccessAnalysis.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

using ValueMap = llvm::DenseMap<Value, Value>;

static tile::MakePtrOp localMakePtrBase(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return localMakePtrBase(Trans.getSrc());

  if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
    return localMakePtrBase(Splat.getSrc());

  if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>()) {
    if (auto Base = localMakePtrBase(AddPtr.getPtr()))
      return Base;
  }

  if (auto Base = Ptr.getDefiningOp<tile::MakePtrOp>())
    if (Base->hasAttr("tile.alloca"))
      return Base;

  return {};
}

static tile::AddPtrOp addPtr(Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>())
    return addPtr(Trans.getSrc());
  return Ptr.getDefiningOp<tile::AddPtrOp>();
}

static void appendUnique(SmallVectorImpl<Value> &Values, ArrayRef<Value> New) {
  for (Value Value : New) {
    if (!llvm::is_contained(Values, Value))
      Values.push_back(Value);
  }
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
  for (auto It : llvm::enumerate(DimCoeffs)) {
    if (It.value() != 0)
      Result = Result + getAffineDimExpr(It.index(), Context) * It.value();
  }
  for (auto It : llvm::enumerate(SymbolCoeffs)) {
    if (It.value() != 0)
      Result = Result + getAffineSymbolExpr(It.index(), Context) * It.value();
  }
  return Result;
}

static std::optional<int64_t> constantAffineExpr(AffineExpr Expr) {
  auto Constant = Expr.dyn_cast<AffineConstantExpr>();
  if (!Constant)
    return std::nullopt;
  return Constant.getValue();
}

static Value extractLastDimElement(OpBuilder &Builder, Location Loc,
                                   Value Input, unsigned Index) {
  auto TensorTy = dyn_cast<RankedTensorType>(Input.getType());
  if (!TensorTy || TensorTy.getRank() == 0)
    return {};

  int64_t LastDim = TensorTy.getShape().back();
  if (LastDim < 2 || LastDim % 2 != 0 || Index >= static_cast<unsigned>(LastDim))
    return {};

  if (LastDim > 2) {
    SmallVector<int64_t, 4> Reshape(TensorTy.getShape().begin(),
                                    TensorTy.getShape().end());
    Reshape.back() = LastDim / 2;
    Reshape.push_back(2);
    Type ReshapeTy =
        RankedTensorType::get(Reshape, TensorTy.getElementType());
    Value Reshaped =
        Builder
            .create<tile::ReshapeOp>(Loc, ReshapeTy, Input,
                                     /*allow_reorder=*/false,
                                     /*efficient_layout=*/false)
            .getResult();
    SmallVector<int64_t, 4> HalfShape(Reshape.begin(), Reshape.end() - 1);
    Type HalfTy = RankedTensorType::get(HalfShape, TensorTy.getElementType());
    auto Split =
        Builder.create<tile::SplitOp>(Loc, HalfTy, HalfTy, Reshaped);
    if (Index % 2 == 0)
      return extractLastDimElement(Builder, Loc, Split.getOutLhs(), Index / 2);
    return extractLastDimElement(Builder, Loc, Split.getOutRhs(), Index / 2);
  }

  SmallVector<int64_t, 4> HalfShape(TensorTy.getShape().begin(),
                                    TensorTy.getShape().end() - 1);
  Type HalfTy = RankedTensorType::get(HalfShape, TensorTy.getElementType());
  auto Split =
      Builder.create<tile::SplitOp>(Loc, HalfTy, HalfTy, Input);
  return Index == 0 ? Split.getOutLhs() : Split.getOutRhs();
}

static bool isSameOrBroadcastOf(Value Mask, Value Base) {
  if (Mask == Base)
    return true;
  if (auto Broadcast = Mask.getDefiningOp<tile::BroadcastOp>())
    return isSameOrBroadcastOf(Broadcast.getSrc(), Base);
  if (auto Expand = Mask.getDefiningOp<tile::ExpandDimsOp>())
    return isSameOrBroadcastOf(Expand.getSrc(), Base);
  return false;
}

static Value splatTo(OpBuilder &Builder, Location Loc, Value Scalar,
                     RankedTensorType ResultTy) {
  if (Scalar.getType() == ResultTy)
    return Scalar;
  return Builder.create<tile::SplatOp>(Loc, ResultTy, Scalar).getResult();
}

static bool isUniformTensorValue(Value V,
                                 llvm::SmallPtrSetImpl<Value> &Visiting) {
  if (!isa<RankedTensorType>(V.getType()))
    return true;
  if (!Visiting.insert(V).second)
    return false;

  Operation *Def = V.getDefiningOp();
  if (!Def)
    return false;
  if (isa<tile::SplatOp>(Def))
    return true;
  if (auto Broadcast = dyn_cast<tile::BroadcastOp>(Def))
    return isUniformTensorValue(Broadcast.getSrc(), Visiting);
  if (auto Expand = dyn_cast<tile::ExpandDimsOp>(Def))
    return isUniformTensorValue(Expand.getSrc(), Visiting);

  StringRef Dialect = Def->getName().getDialectNamespace();
  if (Dialect != arith::ArithDialect::getDialectNamespace() &&
      Dialect != math::MathDialect::getDialectNamespace())
    return false;

  return llvm::all_of(Def->getOperands(), [&](Value Operand) {
    return isUniformTensorValue(Operand, Visiting);
  });
}

static bool isUniformTensorValue(Value V) {
  llvm::SmallPtrSet<Value, 8> Visiting;
  return isUniformTensorValue(V, Visiting);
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

class LocalMemoryElimination {
public:
  LocalMemoryElimination(func::FuncOp Func, const TileAccessAnalysis &Analysis)
      : Func(Func), Analysis(Analysis) {}

  bool run() {
    // Keep local-memory elimination staged. Each phase has a different proof:
    // exact mem2reg forwards stored SSA values, scalar scratch forwards
    // representative/uniform scalar values, and staged forwarding rewrites
    // shared-memory staging loads back to remapped producer loads.
    runExactMem2RegPhase();
    runScalarScratchForwardPhase();
    eraseMarkedOps();
    runStagedLocalForwardPhase();
    eraseDeadLocalStores();
    eraseDeadLocalPointers();
    return Changed;
  }

private:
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

  void runExactMem2RegPhase() {
    ValueMap Values;
    promoteRegion(Func.getBody(), Values);
  }

  void markErase(Operation *Op) {
    if (!EraseSet.insert(Op).second)
      return;
    EraseOps.push_back(Op);
    Changed = true;
  }

  void promoteRegion(Region &Region, ValueMap &Values) {
    for (Block &Block : Region)
      promoteBlock(Block, Values);
  }

  void promoteBlock(Block &Block, ValueMap &Values) {
    SmallVector<Operation *, 32> Worklist;
    for (Operation &Op : Block.without_terminator())
      Worklist.push_back(&Op);

    for (Operation *Op : Worklist) {
      if (!Op->getBlock())
        continue;
      if (auto For = dyn_cast<affine::AffineForOp>(Op)) {
        promoteAffineFor(For, Values);
        continue;
      }
      if (auto For = dyn_cast<scf::ForOp>(Op)) {
        promoteScfFor(For, Values);
        continue;
      }
      if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
        promoteStore(Store, Values);
        continue;
      }
      if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
        promoteLoad(Load, Values);
        continue;
      }
      if (mayTouchMemory(*Op))
        Values.clear();
    }
  }

  void promoteStore(tile::StoreOp Store, ValueMap &Values) {
    FailureOr<TileAccess> Access = Analysis.getAccess(Store.getPtr());
    if (failed(Access) || !Analysis.isLocal(*Access))
      return;
    auto It = Values.find(Store.getPtr());
    if (Store.getMask()) {
      if (It == Values.end() ||
          It->second.getType() != Store.getValue().getType()) {
        Values.erase(Store.getPtr());
        Stores.push_back(Store);
        return;
      }
      OpBuilder Builder(Store);
      Values[Store.getPtr()] =
          Builder
              .create<arith::SelectOp>(Store.getLoc(), Store.getMask(),
                                       Store.getValue(), It->second)
              .getResult();
      Stores.push_back(Store);
      return;
    }

    Values[Store.getPtr()] = Store.getValue();
    Stores.push_back(Store);
  }

  void promoteLoad(tile::LoadOp Load, ValueMap &Values) {
    FailureOr<TileAccess> Access = Analysis.getAccess(Load.getPtr());
    if (failed(Access) || !Analysis.isLocal(*Access))
      return;
    if (Load.getOther()) {
      Values.erase(Load.getPtr());
      return;
    }
    auto It = Values.find(Load.getPtr());
    if (It != Values.end() &&
        It->second.getType() == Load.getResult().getType()) {
      Load.getResult().replaceAllUsesWith(It->second);
      markErase(Load.getOperation());
      return;
    }

    OpBuilder Builder(Load);
    Value Stored = findStoredValueForAccess(Load, *Access, Builder);
    if (!Stored || Stored.getType() != Load.getResult().getType())
      return;

    Load.getResult().replaceAllUsesWith(Stored);
    markErase(Load.getOperation());
  }

  bool mayTouchMemory(Operation &Op) const {
    return llvm::TypeSwitch<Operation *, bool>(&Op)
        .Case<tile::StoreOp, tile::LoadOp, tile::AddPtrOp, tile::MakePtrOp>(
            [](auto) { return false; })
        .Default([](Operation *Leaf) { return !isMemoryEffectFree(Leaf); });
  }

  Value findStoredValueForAccess(tile::LoadOp Load, TileAccess LoadAccess,
                                 OpBuilder &Builder) {
    for (tile::StoreOp Store : llvm::reverse(Stores)) {
      if (!Store->getBlock())
        continue;
      if (Store->getBlock() != Load->getBlock())
        continue;
      if (!Store->isBeforeInBlock(Load.getOperation()))
        continue;
      FailureOr<TileAccess> StoreAccess = Analysis.getAccess(Store.getPtr());
      if (failed(StoreAccess))
        continue;
      bool SameAddress = Analysis.sameAddress(*StoreAccess, LoadAccess);
      FailureOr<AccessImage> StoreImage =
          Analysis.getAccessImage(*Store.getOperation());
      FailureOr<AccessImage> LoadImage =
          Analysis.getAccessImage(*Load.getOperation());
      if (failed(StoreImage) || failed(LoadImage))
        continue;
      if (Value Slice = findStoredSliceValue(Store, *StoreImage, Load,
                                             *LoadImage, Builder))
        return Slice;

      if (Store.getMask())
        continue;
      if (SameAddress)
        return Store.getValue();
      if (sameAccessImage(*StoreImage, *LoadImage))
        return Store.getValue();

      std::optional<SmallVector<int32_t, 4>> TransposeOrder =
          matchingTransposeOrder(*StoreImage, *LoadImage);
      if (!TransposeOrder || !isa<RankedTensorType>(Store.getValue().getType()))
        continue;
      return Builder
          .create<tile::TransOp>(Load.getLoc(), Load.getResult().getType(),
                                 Store.getValue(),
                                 Builder.getDenseI32ArrayAttr(*TransposeOrder))
          .getResult();
    }
    return {};
  }

  Value findStoredSliceValue(tile::StoreOp Store, const AccessImage &StoreImage,
                             tile::LoadOp Load, const AccessImage &LoadImage,
                             OpBuilder &Builder) {
    if (StoreImage.Base != LoadImage.Base)
      return {};
    if (Store.getMask()) {
      if (!Load.getMask() ||
          !isSameOrBroadcastOf(Store.getMask(), Load.getMask()))
        return {};
    }

    auto StoreTy = dyn_cast<RankedTensorType>(Store.getValue().getType());
    auto LoadTy = dyn_cast<RankedTensorType>(Load.getResult().getType());
    if (!StoreTy || !LoadTy || StoreTy.getRank() != LoadTy.getRank() + 1)
      return {};
    if (!llvm::equal(StoreTy.getShape().drop_back(), LoadTy.getShape()))
      return {};

    AffineMap StoreMap = StoreImage.AccessMap.getAffineMap();
    AffineMap LoadMap = LoadImage.AccessMap.getAffineMap();
    if (StoreMap.getNumResults() != 1 || LoadMap.getNumResults() != 1)
      return {};

    SmallVector<Value, 4> Symbols(StoreImage.AccessMap.getOperands());
    appendUnique(Symbols, LoadImage.AccessMap.getOperands());
    AffineExpr StoreExpr =
        remapSymbols(StoreMap.getResult(0), StoreImage.AccessMap.getOperands(),
                     Symbols);
    AffineExpr LoadExpr =
        remapSymbols(LoadMap.getResult(0), LoadImage.AccessMap.getOperands(),
                     Symbols);
    if (!StoreExpr || !LoadExpr)
      return {};

    MLIRContext *Context = StoreExpr.getContext();
    SmallVector<AffineExpr, 4> DimReplacements;
    for (unsigned I = 0; I < LoadTy.getRank(); ++I)
      DimReplacements.push_back(getAffineDimExpr(I, Context));

    int64_t LastDim = StoreTy.getShape().back();
    if (ShapedType::isDynamic(LastDim) || LastDim <= 0)
      return {};

    for (int64_t Column = 0; Column < LastDim; ++Column) {
      SmallVector<AffineExpr, 4> Replacements = DimReplacements;
      Replacements.push_back(getAffineConstantExpr(Column, Context));
      AffineExpr Candidate = simplifyAffineExpr(
          StoreExpr.replaceDims(Replacements), LoadTy.getRank(),
          Symbols.size());
      AffineExpr Difference =
          simplifyAffineExpr(LoadExpr - Candidate, LoadTy.getRank(),
                             Symbols.size());
      std::optional<int64_t> Constant = constantAffineExpr(Difference);
      if (!Constant || *Constant != 0)
        continue;
      return extractLastDimElement(Builder, Load.getLoc(), Store.getValue(),
                                   Column);
    }
    return {};
  }

  Value findRepresentativeScalarScratchValue(tile::LoadOp Load) {
    if (Load.getOther())
      return {};
    FailureOr<TileAccess> LoadAccess = Analysis.getAccess(Load.getPtr());
    if (failed(LoadAccess) || !Analysis.isLocal(*LoadAccess))
      return {};

    for (tile::StoreOp Store : llvm::reverse(Stores)) {
      if (!Store->getBlock())
        continue;
      if (Store->getBlock() != Load->getBlock())
        continue;
      if (!Store->isBeforeInBlock(Load.getOperation()))
        continue;
      if (!Store.getMask())
        continue;

      FailureOr<TileAccess> StoreAccess = Analysis.getAccess(Store.getPtr());
      if (failed(StoreAccess) || !Analysis.sameAddress(*StoreAccess, *LoadAccess))
        continue;

      auto Splat = Store.getValue().getDefiningOp<tile::SplatOp>();
      if (Splat && Splat.getSrc().getType() == Load.getResult().getType())
        return Splat.getSrc();
    }
    return {};
  }

  void runScalarScratchForwardPhase() {
    SmallVector<tile::LoadOp, 16> Loads;
    Func.walk([&](tile::LoadOp Load) {
      if (Load->getBlock())
        Loads.push_back(Load);
    });

    for (tile::LoadOp Load : Loads) {
      if (!Load->getBlock())
        continue;
      Value Scalar = findRepresentativeScalarScratchValue(Load);
      if (!Scalar)
        continue;
      Load.getResult().replaceAllUsesWith(Scalar);
      markErase(Load.getOperation());
    }

    SmallVector<tile::SplatOp, 16> Splats;
    Func.walk([&](tile::SplatOp Splat) {
      if (Splat.getSrc().getDefiningOp<tile::LoadOp>())
        Splats.push_back(Splat);
    });

    for (tile::SplatOp Splat : Splats) {
      if (!Splat->getBlock())
        continue;
      auto Load = Splat.getSrc().getDefiningOp<tile::LoadOp>();
      if (!Load || !Load->getBlock() || Load.getOther() || Load.getMask())
        continue;

      FailureOr<TileAccess> LoadAccess = Analysis.getAccess(Load.getPtr());
      if (failed(LoadAccess) || !Analysis.isLocal(*LoadAccess))
        continue;

      for (tile::StoreOp Store : llvm::reverse(Stores)) {
        if (!Store->getBlock())
          continue;
        if (Store.getMask())
          continue;
        if (!Store->isBeforeInBlock(Load.getOperation()))
          continue;

        FailureOr<TileAccess> StoreAccess = Analysis.getAccess(Store.getPtr());
        if (failed(StoreAccess) || !Analysis.sameAddress(*StoreAccess, *LoadAccess))
          continue;
        if (Store.getValue().getType() != Splat.getResult().getType() ||
            !isUniformTensorValue(Store.getValue()))
          continue;

        Splat.getResult().replaceAllUsesWith(Store.getValue());
        if (llvm::all_of(Load.getResult().getUsers(), [&](Operation *User) {
              return User == Splat.getOperation();
            }))
          markErase(Load.getOperation());
        markErase(Splat.getOperation());
        break;
      }
    }
  }

  template <typename LoopOp>
  void promoteLoopWithState(LoopOp For, ValueMap &Values) {
    llvm::SetVector<Value> TouchedPointers;
    collectPromotablePointerUses(For.getOperation(), TouchedPointers);
    SmallVector<Value, 8> StoredPointers;
    collectStoredPointers(For.getOperation(), StoredPointers);

    SmallVector<Value, 4> CarriedPointers;
    SmallVector<Value, 4> InitValues;
    for (Value Ptr : TouchedPointers) {
      auto It = Values.find(Ptr);
      if (It == Values.end())
        continue;
      if (!llvm::is_contained(StoredPointers, Ptr))
        continue;
      CarriedPointers.push_back(Ptr);
      InitValues.push_back(It->second);
    }

    if (CarriedPointers.empty()) {
      ValueMap InnerValues = Values;
      if (!StoredPointers.empty()) {
        for (Value Ptr : StoredPointers)
          InnerValues.erase(Ptr);
        promoteRegion(For.getRegion(), InnerValues);
        for (Value Ptr : StoredPointers)
          Values.erase(Ptr);
        return;
      }
      promoteRegion(For.getRegion(), InnerValues);
      return;
    }

    IRRewriter Rewriter(For.getContext());
    unsigned OldResultCount = For.getNumResults();
    FailureOr<LoopLikeOpInterface> NewLoop = For.replaceWithAdditionalYields(
        Rewriter, InitValues,
        /*replaceInitOperandUsesInLoop=*/false,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument> NewIterArgs) {
          return SmallVector<Value>(NewIterArgs.begin(), NewIterArgs.end());
        });

    if (failed(NewLoop)) {
      for (Value Ptr : StoredPointers)
        Values.erase(Ptr);
      return;
    }

    auto NewFor = cast<LoopOp>((*NewLoop).getOperation());
    ValueMap InnerValues = Values;
    for (Value Ptr : StoredPointers) {
      if (!llvm::is_contained(CarriedPointers, Ptr))
        InnerValues.erase(Ptr);
    }

    ArrayRef<BlockArgument> NewIterArgs =
        NewFor.getBody()->getArguments().take_back(CarriedPointers.size());
    for (auto It : llvm::enumerate(CarriedPointers))
      InnerValues[It.value()] = NewIterArgs[It.index()];

    promoteRegion(NewFor.getRegion(), InnerValues);

    Operation *Terminator = NewFor.getBody()->getTerminator();
    unsigned FirstNewYield =
        Terminator->getNumOperands() - CarriedPointers.size();
    for (auto It : llvm::enumerate(CarriedPointers)) {
      Value Yield = InnerValues.lookup(It.value());
      if (!Yield || Yield.getType() != InitValues[It.index()].getType())
        Yield = NewIterArgs[It.index()];
      Terminator->setOperand(FirstNewYield + It.index(), Yield);
    }

    for (auto It : llvm::enumerate(CarriedPointers))
      Values[It.value()] = NewFor.getResult(OldResultCount + It.index());
    for (Value Ptr : StoredPointers) {
      if (!llvm::is_contained(CarriedPointers, Ptr))
        Values.erase(Ptr);
    }
  }

  void promoteAffineFor(affine::AffineForOp For, ValueMap &Values) {
    promoteLoopWithState(For, Values);
  }

  void promoteScfFor(scf::ForOp For, ValueMap &Values) {
    promoteLoopWithState(For, Values);
  }

  void collectPromotablePointerUses(Operation *Scope,
                                    llvm::SetVector<Value> &Pointers) {
    Scope->walk([&](Operation *Op) {
      Value Ptr;
      if (auto Load = dyn_cast<tile::LoadOp>(Op))
        Ptr = Load.getPtr();
      else if (auto Store = dyn_cast<tile::StoreOp>(Op))
        Ptr = Store.getPtr();
      else
        return;

      FailureOr<TileAccess> Access = Analysis.getAccess(Ptr);
      if (succeeded(Access) && Analysis.isLocal(*Access))
        Pointers.insert(Ptr);
    });
  }

  void collectStoredPointers(Operation *Scope, SmallVectorImpl<Value> &Pointers) {
    Scope->walk([&](tile::StoreOp Store) {
      FailureOr<TileAccess> Access = Analysis.getAccess(Store.getPtr());
      if (failed(Access) || !Analysis.isLocal(*Access))
        return;
      if (!llvm::is_contained(Pointers, Store.getPtr()))
        Pointers.push_back(Store.getPtr());
    });
  }

  Value findLastStoreValueForPointer(Operation *Scope, Value Ptr) {
    Value Result;
    Scope->walk([&](tile::StoreOp Store) {
      if (Store.getPtr() == Ptr && !Store.getMask())
        Result = Store.getValue();
    });
    return Result;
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
    int64_t Stride = 1;
    for (auto It : llvm::enumerate(Local.Shape)) {
      int64_t Extent = It.value();
      int64_t DimStride = DimCoeffs[It.index()];
      if (ShapedType::isDynamic(Extent) || Extent <= 0 || DimStride <= 0)
        return std::nullopt;
      Strides.push_back(DimStride);
      Stride = std::max(Stride, DimStride * Extent);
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
          !isSameOrBroadcastOf(Load.getMask(), ForwardStore->Store.getMask()))
        continue;
      if (ForwardStore->Producer.getMask() &&
          !isSameOrBroadcastOf(Load.getMask(), ForwardStore->Producer.getMask()))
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
      Changed = true;
      return true;
    }
    return false;
  }

  void runStagedLocalForwardPhase() {
    SmallVector<tile::LoadOp, 32> Loads;
    Func.walk([&](tile::LoadOp Load) {
      if (localMakePtrBase(Load.getPtr()))
        Loads.push_back(Load);
    });

    DominanceInfo Dominance(Func);
    for (tile::LoadOp Load : Loads) {
      if (Load->getBlock())
        forwardOneStagedLoad(Load, Dominance);
    }
  }

  void eraseDeadLocalStores() {
    SmallPtrSet<Operation *, 16> BasesWithLoads;
    Func.walk([&](tile::LoadOp Load) {
      if (tile::MakePtrOp Base = localMakePtrBase(Load.getPtr()))
        BasesWithLoads.insert(Base.getOperation());
    });

    SmallVector<tile::StoreOp, 32> DeadStores;
    Func.walk([&](tile::StoreOp Store) {
      tile::MakePtrOp Base = localMakePtrBase(Store.getPtr());
      if (Base && !BasesWithLoads.contains(Base.getOperation()))
        DeadStores.push_back(Store);
    });
    for (tile::StoreOp Store : llvm::reverse(DeadStores)) {
      if (Store->getBlock()) {
        Store.erase();
        Changed = true;
      }
    }
  }

  void eraseMarkedOps() {
    for (Operation *Op : llvm::reverse(EraseOps)) {
      if (Op->getBlock())
        Op->erase();
    }

    SmallPtrSet<Operation *, 16> BasesWithRemainingLoads;
    for (tile::StoreOp Store : Stores) {
      FailureOr<TileAccess> StoreAccess = Analysis.getAccess(Store.getPtr());
      if (failed(StoreAccess) || !Analysis.isLocal(*StoreAccess))
        continue;
      Func.walk([&](tile::LoadOp Load) {
        FailureOr<TileAccess> LoadAccess = Analysis.getAccess(Load.getPtr());
        if (succeeded(LoadAccess) && StoreAccess->Base == LoadAccess->Base)
          BasesWithRemainingLoads.insert(StoreAccess->Base.getOperation());
      });
    }

    for (tile::StoreOp Store : llvm::reverse(Stores)) {
      if (!Store->getBlock())
        continue;
      FailureOr<TileAccess> Access = Analysis.getAccess(Store.getPtr());
      if (failed(Access) || !Analysis.isLocal(*Access))
        continue;
      if (BasesWithRemainingLoads.contains(Access->Base.getOperation()))
        continue;
      Store.erase();
      Changed = true;
    }
  }

  void eraseDeadLocalPointers() {
    bool Erased = true;
    while (Erased) {
      Erased = false;
      Func.walk([&](tile::AddPtrOp AddPtr) {
        if (!AddPtr->use_empty())
          return;
        FailureOr<TileAccess> Access = Analysis.getAccess(AddPtr.getResult());
        if (failed(Access) || !Analysis.isLocal(*Access))
          return;
        AddPtr.erase();
        Erased = true;
      });
    }

    SmallVector<tile::MakePtrOp, 4> DeadBases;
    Func.walk([&](tile::MakePtrOp MakePtr) {
      if (!MakePtr->hasAttr("tile.source_arg") && MakePtr->use_empty())
        DeadBases.push_back(MakePtr);
    });
    for (tile::MakePtrOp MakePtr : DeadBases)
      MakePtr.erase();
  }

  func::FuncOp Func;
  const TileAccessAnalysis &Analysis;
  SmallVector<Operation *, 32> EraseOps;
  // Stores discovered by the exact mem2reg phase are reused by the scalar
  // broadcast phase. Staged local forwarding scans its own local stores.
  SmallVector<tile::StoreOp, 32> Stores;
  SmallPtrSet<Operation *, 32> EraseSet;
  bool Changed = false;
};

class TileLiftMem2RegPass
    : public PassWrapper<TileLiftMem2RegPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftMem2RegPass)

  StringRef getArgument() const final { return "tilelift-mem2reg"; }

  StringRef getDescription() const final {
    return "Eliminate local Tile IR memory with staged SSA forwarding.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, func::FuncDialect,
                    scf::SCFDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    const TileAccessAnalysis &Analysis = getAnalysis<TileAccessAnalysis>();
    for (func::FuncOp Func : getOperation().getOps<func::FuncOp>()) {
      if (Func.isDeclaration())
        continue;
      LocalMemoryElimination(Func, Analysis).run();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftMem2RegPass() {
  return std::make_unique<TileLiftMem2RegPass>();
}

} // namespace tile_lift
