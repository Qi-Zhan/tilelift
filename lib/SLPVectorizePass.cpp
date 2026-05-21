#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

static RankedTensorType rankedTensor(Type Ty) {
  return dyn_cast<RankedTensorType>(Ty);
}

static SmallVector<int64_t, 4> shape(Type Ty) {
  SmallVector<int64_t, 4> Shape;
  if (auto Tensor = rankedTensor(Ty))
    Shape.assign(Tensor.getShape().begin(), Tensor.getShape().end());
  return Shape;
}

static Type appendLaneDim(Type Ty, unsigned Width) {
  auto Tensor = rankedTensor(Ty);
  if (!Tensor)
    return {};
  SmallVector<int64_t, 4> Shape(Tensor.getShape().begin(),
                                Tensor.getShape().end());
  Shape.push_back(Width);
  return RankedTensorType::get(Shape, Tensor.getElementType());
}

static Type pointerElementType(Type Ty) {
  if (auto Ptr = dyn_cast<tile::PointerType>(Ty))
    return Ptr;
  auto Tensor = rankedTensor(Ty);
  if (!Tensor)
    return {};
  return dyn_cast<tile::PointerType>(Tensor.getElementType());
}

static Type pointerTensorType(Type PtrLikeTy, ArrayRef<int64_t> Shape) {
  Type Ptr = pointerElementType(PtrLikeTy);
  if (!Ptr)
    return {};
  return RankedTensorType::get(Shape, Ptr);
}

static bool sameValueOrNull(Value Lhs, Value Rhs) {
  if (!Lhs || !Rhs)
    return !Lhs && !Rhs;
  return Lhs == Rhs;
}

static bool isSupportedWidth(unsigned Width) {
  return Width == 2 || Width == 3 || Width == 4 || Width == 8;
}

static std::optional<int64_t> splatInteger(Value V) {
  APInt Int;
  if (matchPattern(V, m_ConstantInt(&Int)))
    return Int.getSExtValue();

  auto Splat = V.getDefiningOp<tile::SplatOp>();
  if (!Splat)
    return std::nullopt;
  if (matchPattern(Splat.getSrc(), m_ConstantInt(&Int)))
    return Int.getSExtValue();
  return std::nullopt;
}

static std::optional<int64_t> offsetLane(Value Offset, Value Base) {
  if (Offset == Base)
    return 0;

  auto OffsetCast = Offset.getDefiningOp<arith::IndexCastOp>();
  auto BaseCast = Base.getDefiningOp<arith::IndexCastOp>();
  if (OffsetCast && BaseCast)
    return offsetLane(OffsetCast.getIn(), BaseCast.getIn());

  auto Add = Offset.getDefiningOp<arith::AddIOp>();
  if (!Add)
    return std::nullopt;

  if (Add.getLhs() == Base)
    return splatInteger(Add.getRhs());
  if (Add.getRhs() == Base)
    return splatInteger(Add.getLhs());
  return std::nullopt;
}

struct PointerGroup {
  Value BasePtr;
  Value BaseOffset;
  Value Mask;
  Type PtrTy;
  Type OffsetTy;
  SmallVector<int64_t, 4> BaseShape;
  unsigned Width = 0;
};

struct LaneOffset {
  Value Base;
  int64_t Lane = 0;
};

struct PackedReductionGroup {
  SmallVector<affine::AffineForOp, 8> Loops;
  SmallVector<tile::LoadOp, 8> Loads;
  PointerGroup LoadPtrGroup;
};

static std::optional<PointerGroup>
matchContiguousPointers(ArrayRef<Value> Ptrs, ArrayRef<Value> Masks) {
  if (Ptrs.empty() || !isSupportedWidth(Ptrs.size()))
    return std::nullopt;

  auto First = Ptrs.front().getDefiningOp<tile::AddPtrOp>();
  if (!First)
    return std::nullopt;

  PointerGroup Group;
  Group.BasePtr = First.getPtr();
  Group.BaseOffset = First.getOffset();
  Group.Mask = Masks.empty() ? Value() : Masks.front();
  Group.PtrTy = First.getResult().getType();
  Group.OffsetTy = First.getOffset().getType();
  Group.BaseShape = shape(First.getResult().getType());
  Group.Width = Ptrs.size();

  if (!rankedTensor(Group.PtrTy) || !rankedTensor(Group.OffsetTy))
    return std::nullopt;

  for (auto It : llvm::enumerate(Ptrs)) {
    auto AddPtr = It.value().getDefiningOp<tile::AddPtrOp>();
    if (!AddPtr || AddPtr.getPtr() != Group.BasePtr)
      return std::nullopt;
    if (AddPtr.getResult().getType() != Group.PtrTy ||
        AddPtr.getOffset().getType() != Group.OffsetTy)
      return std::nullopt;
    auto Lane = offsetLane(AddPtr.getOffset(), Group.BaseOffset);
    if (!Lane || *Lane != static_cast<int64_t>(It.index()))
      return std::nullopt;
  }

  for (Value Mask : Masks) {
    if (!sameValueOrNull(Mask, Group.Mask))
      return std::nullopt;
  }

  return Group;
}

static bool sameAttributes(Operation *Lhs, Operation *Rhs) {
  return Lhs->getAttrDictionary() == Rhs->getAttrDictionary();
}

static bool isPointwiseVectorizable(Operation *Op) {
  if (!Op || Op->getNumResults() != 1 || Op->getNumRegions() != 0)
    return false;
  if (isa<tile::LoadOp, tile::StoreOp, tile::AddPtrOp, tile::MakePtrOp>(Op))
    return false;
  if (isa<MemoryEffectOpInterface>(Op) &&
      !cast<MemoryEffectOpInterface>(Op).hasNoEffect())
    return false;

  StringRef Dialect = Op->getName().getDialectNamespace();
  if (Dialect == arith::ArithDialect::getDialectNamespace())
    return !isa<arith::ConstantOp>(Op);
  if (Dialect == math::MathDialect::getDialectNamespace())
    return true;
  if (Dialect == tile::TileDialect::getDialectNamespace())
    return isa<tile::CastOp, tile::SelectOp>(Op);
  return false;
}

static bool isScalarLoopVectorizable(Operation *Op) {
  if (!Op || Op->getNumResults() != 1 || Op->getNumRegions() != 0)
    return false;
  if (rankedTensor(Op->getResult(0).getType()))
    return false;
  if (isa<MemoryEffectOpInterface>(Op) &&
      !cast<MemoryEffectOpInterface>(Op).hasNoEffect())
    return false;

  StringRef Dialect = Op->getName().getDialectNamespace();
  return Dialect == arith::ArithDialect::getDialectNamespace() ||
         Dialect == math::MathDialect::getDialectNamespace();
}

static bool isLoopSLPClonable(Operation *Op) {
  if (!Op || Op->getNumRegions() != 0)
    return false;
  if (isa<tile::StoreOp, tile::MakePtrOp>(Op))
    return false;
  if (isa<tile::LoadOp, tile::AddPtrOp, tile::SplatOp, tile::MakeRangeOp,
          tile::ExpandDimsOp, tile::BroadcastOp>(Op))
    return true;
  if (auto Constant = dyn_cast<arith::ConstantOp>(Op))
    return !rankedTensor(Constant.getResult().getType());
  return isPointwiseVectorizable(Op);
}

static Value rootPointerBase(Value Ptr) {
  while (true) {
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
}

class SLPVectorizer {
public:
  explicit SLPVectorizer(func::FuncOp Func) : Func(Func) {}

  bool run() {
    bool Changed = false;
    SmallVector<Block *, 16> Blocks;
    Func.walk([&](Block *Block) { Blocks.push_back(Block); });
    for (Block *Block : Blocks)
      Changed |= vectorizeBlock(*Block);

    SmallVector<affine::AffineForOp, 16> Loops;
    Func.walk([&](affine::AffineForOp For) { Loops.push_back(For); });
    for (affine::AffineForOp For : llvm::reverse(Loops)) {
      if (For->getBlock())
        Changed |= tryVectorizeStaticLoop(For);
    }
    return Changed;
  }

private:
  func::FuncOp Func;
  llvm::SmallPtrSet<Operation *, 32> TreeOps;
  llvm::SmallPtrSet<Operation *, 16> StoreOps;
  DenseMap<Value, Value> VectorMemo;
  DenseMap<Value, Value> LoopVectorMemo;
  SmallVector<Operation *, 32> DeadCandidates;

  bool vectorizeBlock(Block &Block) {
    SmallVector<tile::StoreOp, 16> Stores;
    for (Operation &Op : Block) {
      if (auto Store = dyn_cast<tile::StoreOp>(Op))
        Stores.push_back(Store);
    }

    bool Changed = false;
    for (unsigned I = 0; I < Stores.size();) {
      bool Matched = false;
      for (unsigned Width : {8u, 4u, 3u, 2u}) {
        if (I + Width > Stores.size())
          continue;
        if (tryVectorizeStoreGroup(ArrayRef(Stores).slice(I, Width))) {
          Changed = true;
          Matched = true;
          I += Width;
          break;
        }
      }
      if (!Matched)
        ++I;
    }
    return Changed;
  }

  bool tryVectorizeStoreGroup(ArrayRef<tile::StoreOp> Stores) {
    TreeOps.clear();
    StoreOps.clear();
    VectorMemo.clear();
    DeadCandidates.clear();

    SmallVector<Value, 8> StorePtrs;
    SmallVector<Value, 8> StoreMasks;
    SmallVector<Value, 8> StoreValues;
    for (tile::StoreOp Store : Stores) {
      StorePtrs.push_back(Store.getPtr());
      StoreMasks.push_back(Store.getMask());
      StoreValues.push_back(Store.getValue());
      StoreOps.insert(Store.getOperation());
      if (Operation *PtrDef = Store.getPtr().getDefiningOp())
        DeadCandidates.push_back(PtrDef);
    }

    auto StorePtrGroup = matchContiguousPointers(StorePtrs, StoreMasks);
    if (!StorePtrGroup)
      return false;
    if (!sameStoreAttrs(Stores))
      return false;
    if (!canVectorizeValues(StoreValues, 0))
      return false;
    if (!treeHasNoExternalUsers())
      return false;

    OpBuilder Builder(Stores.front());
    Value VectorValue = buildVectorValue(Builder, StoreValues);
    if (!VectorValue)
      return false;
    Value VectorPtr = buildVectorPointer(Builder, *StorePtrGroup);
    Value VectorMask = buildVectorMask(Builder, *StorePtrGroup);
    if (!VectorPtr || (StorePtrGroup->Mask && !VectorMask))
      return false;

    tile::StoreOp FirstStore = Stores.front();
    Builder.create<tile::StoreOp>(FirstStore.getLoc(), VectorPtr, VectorValue,
                                  VectorMask, FirstStore.getCacheAttr(),
                                  FirstStore.getEvictAttr(),
                                  FirstStore.getIgnoreCtaAttr());

    for (tile::StoreOp Store : llvm::reverse(Stores))
      Store.erase();
    eraseDeadTree();
    return true;
  }

  bool tryVectorizeStaticLoop(affine::AffineForOp For) {
    if (For.getNumRegionIterArgs() != 0 || For.getNumResults() != 0 ||
        !For.hasConstantLowerBound() || !For.hasConstantUpperBound() ||
        For.getConstantLowerBound() != 0 || For.getStep() != 1)
      return false;

    unsigned Width = For.getConstantUpperBound();
    if (!isSupportedWidth(Width))
      return false;

    auto Yield =
        dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
    if (!Yield || Yield.getNumOperands() != 0)
      return false;

    tile::StoreOp Store;
    for (Operation &Op : For.getBody()->without_terminator()) {
      if (auto Candidate = dyn_cast<tile::StoreOp>(Op)) {
        if (Store)
          return false;
        Store = Candidate;
      }
    }
    if (!Store || !loopBodyIsClosedStoreTree(For, Store))
      return false;
    if (isInvariantPayloadFanout(For, Store))
      return false;

    LoopVectorMemo.clear();
    OpBuilder Builder(For);
    Value Ptr = buildLoopVectorValue(Builder, For, Store.getPtr(), Width);
    Value StoreValue =
        buildLoopVectorValue(Builder, For, Store.getValue(), Width);
    Value Mask = Store.getMask() ? buildLoopVectorValue(Builder, For,
                                                        Store.getMask(), Width)
                                 : Value();
    if (!Ptr || !StoreValue || (Store.getMask() && !Mask))
      return false;

    Builder.create<tile::StoreOp>(Store.getLoc(), Ptr, StoreValue, Mask,
                                  Store.getCacheAttr(), Store.getEvictAttr(),
                                  Store.getIgnoreCtaAttr());
    For.erase();
    return true;
  }

  bool isInvariantPayloadFanout(affine::AffineForOp For, tile::StoreOp Store) {
    if (dependsOnLoopIV(For, Store.getValue()))
      return false;
    if (Store.getMask() && dependsOnLoopIV(For, Store.getMask()))
      return false;

    return isDefinedInsideLoop(For, Store.getValue()) ||
           (Store.getMask() && isDefinedInsideLoop(For, Store.getMask()));
  }

  bool isDefinedInsideLoop(affine::AffineForOp For, Value V) {
    Operation *Def = V.getDefiningOp();
    return Def && For->isAncestor(Def);
  }

  bool dependsOnLoopIV(affine::AffineForOp For, Value V) {
    llvm::SmallPtrSet<Operation *, 16> Visited;
    return dependsOnLoopIV(For, V, Visited);
  }

  bool dependsOnLoopIV(affine::AffineForOp For, Value V,
                       llvm::SmallPtrSetImpl<Operation *> &Visited) {
    if (V == For.getInductionVar())
      return true;

    Operation *Def = V.getDefiningOp();
    if (!Def || !For->isAncestor(Def))
      return false;
    if (!Visited.insert(Def).second)
      return false;

    for (Value Operand : Def->getOperands()) {
      if (dependsOnLoopIV(For, Operand, Visited))
        return true;
    }
    return false;
  }

  bool loopBodyIsClosedStoreTree(affine::AffineForOp For, tile::StoreOp Store) {
    llvm::SmallPtrSet<Operation *, 32> Slice;
    collectLoopSlice(Store.getPtr(), For.getBody(), Slice);
    collectLoopSlice(Store.getValue(), For.getBody(), Slice);
    if (Store.getMask())
      collectLoopSlice(Store.getMask(), For.getBody(), Slice);

    for (Operation &Op : For.getBody()->without_terminator()) {
      if (&Op == Store.getOperation())
        continue;
      if (!Slice.contains(&Op) || !isLoopSLPClonable(&Op))
        return false;
    }

    Value StoreBase = rootPointerBase(Store.getPtr());
    for (Operation *Op : Slice) {
      auto Load = dyn_cast<tile::LoadOp>(Op);
      if (Load && rootPointerBase(Load.getPtr()) == StoreBase)
        return false;
    }
    return true;
  }

  void collectLoopSlice(Value V, Block *Body,
                        llvm::SmallPtrSetImpl<Operation *> &Slice) {
    Operation *Def = V.getDefiningOp();
    if (!Def || Def->getBlock() != Body || Slice.contains(Def))
      return;
    Slice.insert(Def);
    for (Value Operand : Def->getOperands())
      collectLoopSlice(Operand, Body, Slice);
  }

  bool sameStoreAttrs(ArrayRef<tile::StoreOp> Stores) {
    tile::StoreOp First = Stores.front();
    for (tile::StoreOp Store : Stores.drop_front()) {
      if (Store.getCache() != First.getCache() ||
          Store.getEvict() != First.getEvict() ||
          Store.getIgnoreCta() != First.getIgnoreCta())
        return false;
    }
    return true;
  }

  bool canVectorizeValues(ArrayRef<Value> Values, unsigned Depth) {
    if (Values.empty() || Depth > 16)
      return false;
    if (llvm::all_of(Values, [&](Value V) { return V == Values.front(); }))
      return appendLaneDim(Values.front().getType(), Values.size()) != Type();

    if (canVectorizeLoadGroup(Values))
      return true;

    PackedReductionGroup ReductionGroup;
    if (matchPackedReductionGroup(Values, ReductionGroup)) {
      for (affine::AffineForOp For : ReductionGroup.Loops)
        TreeOps.insert(For.getOperation());
      return true;
    }

    Operation *First = Values.front().getDefiningOp();
    if (!isPointwiseVectorizable(First))
      return false;

    for (Value V : Values) {
      Operation *Op = V.getDefiningOp();
      if (!Op || Op->getName() != First->getName() ||
          Op->getNumOperands() != First->getNumOperands() ||
          Op->getNumResults() != 1 || !sameAttributes(Op, First) ||
          Op->getBlock() != First->getBlock())
        return false;
    }

    for (Value V : Values)
      TreeOps.insert(V.getDefiningOp());

    for (unsigned Operand = 0; Operand < First->getNumOperands(); ++Operand) {
      SmallVector<Value, 8> OperandValues;
      for (Value V : Values)
        OperandValues.push_back(V.getDefiningOp()->getOperand(Operand));
      if (!canVectorizeValues(OperandValues, Depth + 1))
        return false;
    }
    return true;
  }

  bool matchPackedReductionGroup(ArrayRef<Value> Values,
                                 PackedReductionGroup &Group) {
    if (Values.empty() || !isSupportedWidth(Values.size()))
      return false;

    SmallVector<Value, 8> LoadPtrs;
    SmallVector<Value, 8> LoadMasks;
    affine::AffineForOp FirstFor;
    Value FirstInit;
    tile::LoadOp FirstLoad;

    for (Value V : Values) {
      auto Result = dyn_cast<OpResult>(V);
      if (!Result || Result.getResultNumber() != 0)
        return false;

      auto For = dyn_cast<affine::AffineForOp>(Result.getOwner());
      if (!For || For.getNumResults() != 1 ||
          For.getNumRegionIterArgs() != 1)
        return false;

      if (!FirstFor) {
        FirstFor = For;
        FirstInit = For.getInits().front();
      } else if (!sameAffineLoopBounds(FirstFor, For) ||
                 For.getInits().front() != FirstInit ||
                 For->getBlock() != FirstFor->getBlock()) {
        return false;
      }

      auto Yield =
          dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
      if (!Yield || Yield.getNumOperands() != 1)
        return false;

      auto Add = Yield.getOperand(0).getDefiningOp<arith::AddFOp>();
      if (!Add)
        return false;

      Value AccArg = For.getRegionIterArgs().front();
      Value LoadValue;
      if (Add.getLhs() == AccArg)
        LoadValue = Add.getRhs();
      else if (Add.getRhs() == AccArg)
        LoadValue = Add.getLhs();
      else
        return false;

      auto Load = LoadValue.getDefiningOp<tile::LoadOp>();
      if (!Load || Load.getOther() || Load.getMask())
        return false;
      if (!FirstLoad)
        FirstLoad = Load;
      if (Load.getCache() != FirstLoad.getCache() ||
          Load.getEvict() != FirstLoad.getEvict() ||
          Load.getIsVolatile() != FirstLoad.getIsVolatile())
        return false;

      Group.Loops.push_back(For);
      Group.Loads.push_back(Load);
      LoadPtrs.push_back(Load.getPtr());
      LoadMasks.push_back(Value());
    }

    PointerGroup PtrGroup;
    if (!matchPackedReductionLoadPointers(Group.Loops, LoadPtrs, PtrGroup))
      return false;
    if (Operation *BasePtrDef = PtrGroup.BasePtr.getDefiningOp()) {
      for (affine::AffineForOp For : Group.Loops) {
        if (For->isAncestor(BasePtrDef))
          return false;
      }
    }

    Group.LoadPtrGroup = PtrGroup;
    return true;
  }

  bool matchPackedReductionLoadPointers(ArrayRef<affine::AffineForOp> Loops,
                                        ArrayRef<Value> Ptrs,
                                        PointerGroup &Group) {
    if (Ptrs.empty() || Ptrs.size() != Loops.size() ||
        !isSupportedWidth(Ptrs.size()))
      return false;

    auto First = Ptrs.front().getDefiningOp<tile::AddPtrOp>();
    if (!First)
      return false;

    auto FirstLane = decomposeLaneOffset(First.getOffset());
    if (!FirstLane || FirstLane->Lane != 0)
      return false;

    Group.BasePtr = First.getPtr();
    Group.BaseOffset = First.getOffset();
    Group.PtrTy = First.getResult().getType();
    Group.OffsetTy = First.getOffset().getType();
    Group.BaseShape = shape(First.getResult().getType());
    Group.Width = Ptrs.size();

    if (!rankedTensor(Group.PtrTy) || !rankedTensor(Group.OffsetTy))
      return false;

    for (auto It : llvm::enumerate(Ptrs)) {
      auto AddPtr = It.value().getDefiningOp<tile::AddPtrOp>();
      if (!AddPtr || AddPtr.getPtr() != Group.BasePtr ||
          AddPtr.getResult().getType() != Group.PtrTy ||
          AddPtr.getOffset().getType() != Group.OffsetTy)
        return false;

      auto Lane = decomposeLaneOffset(AddPtr.getOffset());
      if (!Lane || Lane->Lane != static_cast<int64_t>(It.index()))
        return false;
      if (!sameLoopExpr(FirstLane->Base, Loops.front(), Lane->Base,
                        Loops[It.index()]))
        return false;
    }
    return true;
  }

  std::optional<LaneOffset> decomposeLaneOffset(Value Offset) {
    if (auto Cast = Offset.getDefiningOp<arith::IndexCastOp>()) {
      auto Inner = decomposeLaneOffset(Cast.getIn());
      if (Inner)
        return Inner;
    }

    if (auto Add = Offset.getDefiningOp<arith::AddIOp>()) {
      if (auto Lane = splatInteger(Add.getRhs()))
        return LaneOffset{Add.getLhs(), *Lane};
      if (auto Lane = splatInteger(Add.getLhs()))
        return LaneOffset{Add.getRhs(), *Lane};
    }

    return LaneOffset{Offset, 0};
  }

  bool sameLoopExpr(Value Lhs, affine::AffineForOp LhsFor, Value Rhs,
                    affine::AffineForOp RhsFor) {
    DenseSet<std::pair<Value, Value>> Visited;
    return sameLoopExpr(Lhs, LhsFor, Rhs, RhsFor, Visited);
  }

  bool sameLoopExpr(Value Lhs, affine::AffineForOp LhsFor, Value Rhs,
                    affine::AffineForOp RhsFor,
                    DenseSet<std::pair<Value, Value>> &Visited) {
    if (Lhs == Rhs)
      return true;
    if (Lhs == LhsFor.getInductionVar() && Rhs == RhsFor.getInductionVar())
      return true;

    auto Pair = std::make_pair(Lhs, Rhs);
    if (!Visited.insert(Pair).second)
      return true;

    Operation *LhsDef = Lhs.getDefiningOp();
    Operation *RhsDef = Rhs.getDefiningOp();
    bool LhsLocal = LhsDef && LhsDef->getBlock() == LhsFor.getBody();
    bool RhsLocal = RhsDef && RhsDef->getBlock() == RhsFor.getBody();
    if (!LhsLocal || !RhsLocal)
      return false;
    if (LhsDef->getName() != RhsDef->getName() ||
        LhsDef->getNumOperands() != RhsDef->getNumOperands() ||
        LhsDef->getNumResults() != RhsDef->getNumResults() ||
        LhsDef->getResult(0).getType() != RhsDef->getResult(0).getType() ||
        !sameAttributes(LhsDef, RhsDef) || LhsDef->getNumRegions() != 0 ||
        RhsDef->getNumRegions() != 0)
      return false;

    for (auto It : llvm::zip_equal(LhsDef->getOperands(),
                                   RhsDef->getOperands())) {
      if (!sameLoopExpr(std::get<0>(It), LhsFor, std::get<1>(It), RhsFor,
                        Visited))
        return false;
    }
    return true;
  }

  bool sameAffineLoopBounds(affine::AffineForOp Lhs,
                            affine::AffineForOp Rhs) {
    if (Lhs.getStep() != Rhs.getStep() ||
        Lhs.getLowerBoundMap() != Rhs.getLowerBoundMap() ||
        Lhs.getUpperBoundMap() != Rhs.getUpperBoundMap())
      return false;
    return llvm::equal(Lhs.getLowerBoundOperands(),
                       Rhs.getLowerBoundOperands()) &&
           llvm::equal(Lhs.getUpperBoundOperands(),
                       Rhs.getUpperBoundOperands());
  }

  bool canVectorizeLoadGroup(ArrayRef<Value> Values) {
    SmallVector<Value, 8> Ptrs;
    SmallVector<Value, 8> Masks;
    tile::LoadOp First;
    for (Value V : Values) {
      auto Load = V.getDefiningOp<tile::LoadOp>();
      if (!Load || Load.getOther())
        return false;
      if (!First)
        First = Load;
      if (Load.getCache() != First.getCache() ||
          Load.getEvict() != First.getEvict() ||
          Load.getIsVolatile() != First.getIsVolatile())
        return false;
      Ptrs.push_back(Load.getPtr());
      Masks.push_back(Load.getMask());
    }
    if (!matchContiguousPointers(Ptrs, Masks))
      return false;
    for (Value V : Values) {
      TreeOps.insert(V.getDefiningOp());
      auto Load = V.getDefiningOp<tile::LoadOp>();
      if (Operation *PtrDef = Load.getPtr().getDefiningOp())
        DeadCandidates.push_back(PtrDef);
    }
    return true;
  }

  bool treeHasNoExternalUsers() {
    for (Operation *Op : TreeOps) {
      for (Value Result : Op->getResults()) {
        for (Operation *User : Result.getUsers()) {
          if (!TreeOps.contains(User) && !StoreOps.contains(User))
            return false;
        }
      }
    }
    return true;
  }

  Value buildVectorValue(OpBuilder &Builder, ArrayRef<Value> Values) {
    if (Value Existing = VectorMemo.lookup(Values.front()))
      return Existing;

    if (llvm::all_of(Values, [&](Value V) { return V == Values.front(); }))
      return widenCommonValue(Builder, Values.front(), Values.size());

    if (Value Load = buildVectorLoad(Builder, Values)) {
      VectorMemo[Values.front()] = Load;
      return Load;
    }

    if (Value Reduction = buildPackedReductionLoop(Builder, Values)) {
      VectorMemo[Values.front()] = Reduction;
      return Reduction;
    }

    Operation *First = Values.front().getDefiningOp();
    if (!First)
      return {};

    SmallVector<Value, 4> NewOperands;
    for (unsigned Operand = 0; Operand < First->getNumOperands(); ++Operand) {
      SmallVector<Value, 8> OperandValues;
      for (Value V : Values)
        OperandValues.push_back(V.getDefiningOp()->getOperand(Operand));
      Value NewOperand = buildVectorValue(Builder, OperandValues);
      if (!NewOperand)
        return {};
      NewOperands.push_back(NewOperand);
    }

    OperationState State(First->getLoc(), First->getName());
    State.addOperands(NewOperands);
    State.addTypes(appendLaneDim(First->getResult(0).getType(), Values.size()));
    State.addAttributes(First->getAttrs());
    Operation *NewOp = Builder.create(State);
    Value Result = NewOp->getResult(0);
    VectorMemo[Values.front()] = Result;
    return Result;
  }

  Value buildPackedReductionLoop(OpBuilder &Builder, ArrayRef<Value> Values) {
    PackedReductionGroup Group;
    if (!matchPackedReductionGroup(Values, Group))
      return {};

    affine::AffineForOp FirstFor = Group.Loops.front();
    tile::LoadOp FirstLoad = Group.Loads.front();
    Location Loc = FirstFor.getLoc();
    unsigned Width = Values.size();

    Value Init = widenCommonValue(Builder, FirstFor.getInits().front(), Width);
    if (!Init)
      return {};

    SmallVector<Value, 4> LowerOperands(FirstFor.getLowerBoundOperands());
    SmallVector<Value, 4> UpperOperands(FirstFor.getUpperBoundOperands());
    auto NewFor = Builder.create<affine::AffineForOp>(
        Loc, LowerOperands, FirstFor.getLowerBoundMap(), UpperOperands,
        FirstFor.getUpperBoundMap(), FirstFor.getStep(), ValueRange{Init});

    OpBuilder::InsertionGuard Guard(Builder);
    Builder.setInsertionPointToEnd(NewFor.getBody());

    DenseMap<Value, Value> CloneMap;
    CloneMap[FirstFor.getInductionVar()] = NewFor.getInductionVar();

    Value BaseOffset =
        cloneLoopValue(Builder, FirstFor, Group.LoadPtrGroup.BaseOffset,
                       CloneMap);
    if (!BaseOffset) {
      NewFor.erase();
      return {};
    }

    Value LoadPtr = buildVectorPointerFromBaseOffset(
        Builder, FirstLoad.getLoc(), Group.LoadPtrGroup, BaseOffset);
    if (!LoadPtr) {
      NewFor.erase();
      return {};
    }

    Type LoadTy = appendLaneDim(FirstLoad.getResult().getType(), Width);
    if (!LoadTy) {
      NewFor.erase();
      return {};
    }

    Value PackedLoad =
        Builder
            .create<tile::LoadOp>(FirstLoad.getLoc(), LoadTy, LoadPtr, Value(),
                                  Value(), FirstLoad.getCacheAttr(),
                                  FirstLoad.getEvictAttr(),
                                  FirstLoad.getIsVolatileAttr())
            .getResult();
    Value Acc = NewFor.getRegionIterArgs().front();
    Value Next = Builder.create<arith::AddFOp>(FirstLoad.getLoc(), Acc,
                                               PackedLoad)
                     .getResult();
    Builder.create<affine::AffineYieldOp>(FirstLoad.getLoc(), Next);
    return NewFor.getResult(0);
  }

  Value cloneLoopValue(OpBuilder &Builder, affine::AffineForOp For, Value V,
                       DenseMap<Value, Value> &CloneMap) {
    if (Value Existing = CloneMap.lookup(V))
      return Existing;

    Operation *Def = V.getDefiningOp();
    if (!Def || Def->getBlock() != For.getBody())
      return V;
    if (Def->getNumRegions() != 0 || isa<tile::LoadOp, tile::StoreOp,
                                         tile::AddPtrOp,
                                         affine::AffineYieldOp>(Def))
      return {};

    SmallVector<Value, 4> NewOperands;
    for (Value Operand : Def->getOperands()) {
      Value NewOperand = cloneLoopValue(Builder, For, Operand, CloneMap);
      if (!NewOperand)
        return {};
      NewOperands.push_back(NewOperand);
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(NewOperands);
    State.addTypes(Def->getResultTypes());
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    for (auto It : llvm::zip_equal(Def->getResults(), NewOp->getResults()))
      CloneMap[std::get<0>(It)] = std::get<1>(It);
    return CloneMap.lookup(V);
  }

  Value buildLoopVectorValue(OpBuilder &Builder, affine::AffineForOp For,
                             Value V, unsigned Width) {
    if (Value Existing = LoopVectorMemo.lookup(V))
      return Existing;
    if (V == For.getInductionVar())
      return {};

    Operation *Def = V.getDefiningOp();
    if (!Def || Def->getBlock() != For.getBody()) {
      Type TargetTy = appendLaneDim(V.getType(), Width);
      if (!TargetTy)
        return V;
      return widenValueToType(Builder, V.getLoc(), V, TargetTy);
    }

    if (!isLoopSLPClonable(Def))
      return {};

    if (auto Splat = dyn_cast<tile::SplatOp>(Def)) {
      Type TargetTy = appendLaneDim(Splat.getResult().getType(), Width);
      Value Src =
          buildLoopScalarValueToType(Builder, For, Splat.getSrc(), TargetTy,
                                     Width);
      if (!Src)
        return {};
      LoopVectorMemo[V] = Src;
      return Src;
    }

    if (auto Range = dyn_cast<tile::MakeRangeOp>(Def)) {
      OperationState State(Range.getLoc(), Range->getName());
      State.addTypes(Range.getResult().getType());
      State.addAttributes(Range->getAttrs());
      Operation *NewRange = Builder.create(State);
      Type TargetTy = appendLaneDim(Range.getResult().getType(), Width);
      Value Widened =
          widenValueToType(Builder, Range.getLoc(), NewRange->getResult(0),
                           TargetTy);
      if (Widened)
        LoopVectorMemo[V] = Widened;
      return Widened;
    }

    SmallVector<Value, 4> NewOperands;
    for (Value Operand : Def->getOperands()) {
      Value NewOperand = buildLoopVectorValue(Builder, For, Operand, Width);
      if (!NewOperand)
        return {};
      NewOperands.push_back(NewOperand);
    }

    SmallVector<Type, 4> NewResultTypes;
    for (Type Ty : Def->getResultTypes()) {
      if (Type VectorTy = appendLaneDim(Ty, Width))
        NewResultTypes.push_back(VectorTy);
      else
        NewResultTypes.push_back(Ty);
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(NewOperands);
    State.addTypes(NewResultTypes);
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    for (auto It : llvm::zip_equal(Def->getResults(), NewOp->getResults()))
      LoopVectorMemo[std::get<0>(It)] = std::get<1>(It);
    return LoopVectorMemo.lookup(V);
  }

  Value buildLoopScalarValueToType(OpBuilder &Builder, affine::AffineForOp For,
                                   Value V, Type TargetTy, unsigned Width) {
    auto TargetTensor = rankedTensor(TargetTy);
    if (!TargetTensor || rankedTensor(V.getType()))
      return {};

    if (Value Existing = LoopVectorMemo.lookup(V)) {
      if (Existing.getType() == TargetTy)
        return Existing;
    }

    Location Loc = V.getLoc();
    if (V == For.getInductionVar()) {
      Value Lane = buildLaneOffsets(Builder, Loc, TargetTensor.getShape(),
                                    TargetTensor.getElementType());
      LoopVectorMemo[V] = Lane;
      return Lane;
    }

    Operation *Def = V.getDefiningOp();
    if (!Def || Def->getBlock() != For.getBody()) {
      Value Widened = widenValueToType(Builder, Loc, V, TargetTy);
      if (Widened)
        LoopVectorMemo[V] = Widened;
      return Widened;
    }

    if (auto Constant = dyn_cast<arith::ConstantOp>(Def)) {
      OperationState State(Constant.getLoc(), Constant->getName());
      State.addTypes(Constant.getResult().getType());
      State.addAttributes(Constant->getAttrs());
      Operation *NewConstant = Builder.create(State);
      Value Widened = widenValueToType(Builder, Constant.getLoc(),
                                       NewConstant->getResult(0), TargetTy);
      if (Widened)
        LoopVectorMemo[V] = Widened;
      return Widened;
    }

    if (!isScalarLoopVectorizable(Def))
      return {};

    SmallVector<Value, 4> NewOperands;
    for (Value Operand : Def->getOperands()) {
      if (rankedTensor(Operand.getType())) {
        Value NewOperand = buildLoopVectorValue(Builder, For, Operand, Width);
        if (!NewOperand)
          return {};
        NewOperands.push_back(NewOperand);
        continue;
      }

      Type OperandTy =
          RankedTensorType::get(TargetTensor.getShape(), Operand.getType());
      Value NewOperand =
          buildLoopScalarValueToType(Builder, For, Operand, OperandTy, Width);
      if (!NewOperand)
        return {};
      NewOperands.push_back(NewOperand);
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(NewOperands);
    State.addTypes(TargetTy);
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    Value Result = NewOp->getResult(0);
    LoopVectorMemo[V] = Result;
    return Result;
  }

  Value buildVectorLoad(OpBuilder &Builder, ArrayRef<Value> Values) {
    SmallVector<Value, 8> Ptrs;
    SmallVector<Value, 8> Masks;
    tile::LoadOp First;
    for (Value V : Values) {
      auto Load = V.getDefiningOp<tile::LoadOp>();
      if (!Load)
        return {};
      if (!First)
        First = Load;
      Ptrs.push_back(Load.getPtr());
      Masks.push_back(Load.getMask());
    }

    auto PtrGroup = matchContiguousPointers(Ptrs, Masks);
    if (!PtrGroup)
      return {};
    Value Ptr = buildVectorPointer(Builder, *PtrGroup);
    Value Mask = buildVectorMask(Builder, *PtrGroup);
    if (!Ptr || (PtrGroup->Mask && !Mask))
      return {};

    Type ResultTy = appendLaneDim(First.getResult().getType(), Values.size());
    return Builder
        .create<tile::LoadOp>(First.getLoc(), ResultTy, Ptr, Mask, Value(),
                              First.getCacheAttr(), First.getEvictAttr(),
                              First.getIsVolatileAttr())
        .getResult();
  }

  Value buildVectorPointer(OpBuilder &Builder, const PointerGroup &Group) {
    Location Loc = Group.BaseOffset.getLoc();
    return buildVectorPointerFromBaseOffset(Builder, Loc, Group,
                                            Group.BaseOffset);
  }

  Value buildVectorPointerFromBaseOffset(OpBuilder &Builder, Location Loc,
                                         const PointerGroup &Group,
                                         Value BaseOffset) {
    SmallVector<int64_t, 4> VectorShape = Group.BaseShape;
    VectorShape.push_back(Group.Width);

    Value VectorBaseOffset =
        appendMinorDim(Builder, Loc, BaseOffset, VectorShape, Group.OffsetTy);
    if (!VectorBaseOffset)
      return {};

    Type OffsetElemTy = rankedTensor(Group.OffsetTy).getElementType();
    Value Lane = buildLaneOffsets(Builder, Loc, VectorShape, OffsetElemTy);
    if (!Lane)
      return {};

    Value Offset = Builder.create<arith::AddIOp>(Loc, VectorBaseOffset, Lane);
    Type PtrTy = pointerTensorType(Group.PtrTy, VectorShape);
    return Builder.create<tile::AddPtrOp>(Loc, PtrTy, Group.BasePtr, Offset)
        .getResult();
  }

  Value buildVectorMask(OpBuilder &Builder, const PointerGroup &Group) {
    if (!Group.Mask)
      return {};
    SmallVector<int64_t, 4> VectorShape = Group.BaseShape;
    VectorShape.push_back(Group.Width);
    Type MaskTy = RankedTensorType::get(VectorShape, Builder.getI1Type());
    return widenValueToType(Builder, Group.Mask.getLoc(), Group.Mask, MaskTy);
  }

  Value widenCommonValue(OpBuilder &Builder, Value V, unsigned Width) {
    Type TargetTy = appendLaneDim(V.getType(), Width);
    if (!TargetTy)
      return {};
    return widenValueToType(Builder, V.getLoc(), V, TargetTy);
  }

  Value widenValueToType(OpBuilder &Builder, Location Loc, Value V,
                         Type TargetTy) {
    if (V.getType() == TargetTy)
      return V;

    auto TargetTensor = rankedTensor(TargetTy);
    if (!TargetTensor)
      return {};

    if (!rankedTensor(V.getType())) {
      return Builder.create<tile::SplatOp>(Loc, TargetTy, V).getResult();
    }

    auto SourceTensor = rankedTensor(V.getType());
    SmallVector<int64_t, 4> ExpandedShape(SourceTensor.getShape().begin(),
                                          SourceTensor.getShape().end());
    ExpandedShape.push_back(1);
    Type ExpandedTy =
        RankedTensorType::get(ExpandedShape, SourceTensor.getElementType());
    Value Expanded = Builder.create<tile::ExpandDimsOp>(
        Loc, ExpandedTy, V,
        Builder.getI32IntegerAttr(ExpandedShape.size() - 1));
    return Builder.create<tile::BroadcastOp>(Loc, TargetTy, Expanded)
        .getResult();
  }

  Value appendMinorDim(OpBuilder &Builder, Location Loc, Value V,
                       ArrayRef<int64_t> TargetShape, Type SourceTy) {
    auto SourceTensor = rankedTensor(SourceTy);
    if (!SourceTensor)
      return {};
    Type TargetTy =
        RankedTensorType::get(TargetShape, SourceTensor.getElementType());
    return widenValueToType(Builder, Loc, V, TargetTy);
  }

  Value buildLaneOffsets(OpBuilder &Builder, Location Loc,
                         ArrayRef<int64_t> TargetShape, Type ElemTy) {
    int64_t Width = TargetShape.back();
    Type RangeTy = RankedTensorType::get({Width}, ElemTy);
    Value Range = Builder.create<tile::MakeRangeOp>(
        Loc, RangeTy, Builder.getI32IntegerAttr(0),
        Builder.getI32IntegerAttr(Width));

    SmallVector<int64_t, 4> CurrentShape{Width};
    for (unsigned I = 0, Rank = TargetShape.size() - 1; I < Rank; ++I) {
      CurrentShape.insert(CurrentShape.begin(), 1);
      Type ExpandedTy = RankedTensorType::get(CurrentShape, ElemTy);
      Range = Builder.create<tile::ExpandDimsOp>(Loc, ExpandedTy, Range,
                                                 Builder.getI32IntegerAttr(0));
    }
    Type TargetTy = RankedTensorType::get(TargetShape, ElemTy);
    return Builder.create<tile::BroadcastOp>(Loc, TargetTy, Range).getResult();
  }

  void eraseDeadTree() {
    SmallVector<Operation *, 64> Candidates;
    for (Operation *Op : TreeOps)
      Candidates.push_back(Op);
    Candidates.append(DeadCandidates.begin(), DeadCandidates.end());

    llvm::sort(Candidates, [](Operation *Lhs, Operation *Rhs) {
      if (Lhs == Rhs)
        return false;
      if (Lhs->getBlock() == Rhs->getBlock())
        return Rhs->isBeforeInBlock(Lhs);
      return Lhs < Rhs;
    });
    Candidates.erase(std::unique(Candidates.begin(), Candidates.end()),
                     Candidates.end());

    for (Operation *Op : Candidates) {
      if (Op && Op->getBlock() && Op->use_empty())
        Op->erase();
    }
  }
};

class TileLiftSLPVectorizePass
    : public PassWrapper<TileLiftSLPVectorizePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftSLPVectorizePass)

  StringRef getArgument() const final { return "tilelift-slp-vectorize"; }
  StringRef getDescription() const final {
    return "Vectorize closed contiguous Tile IR pointwise store trees.";
  }

  void runOnOperation() final {
    getOperation().walk([&](func::FuncOp Func) { SLPVectorizer(Func).run(); });
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftSLPVectorizePass() {
  return std::make_unique<TileLiftSLPVectorizePass>();
}

} // namespace tile_lift
