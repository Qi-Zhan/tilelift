#include "TileLift/Passes.h"

#include "TileLift/AccessAnalysis.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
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

class TileMem2Reg {
public:
  TileMem2Reg(func::FuncOp Func, const TileAccessAnalysis &Analysis)
      : Func(Func), Analysis(Analysis) {}

  bool run() {
    ValueMap Values;
    promoteRegion(Func.getBody(), Values);
    eraseMarkedOps();
    eraseDeadLocalPointers();
    return Changed;
  }

private:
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

    if (Store.getMask()) {
      Values.erase(Store.getPtr());
      return;
    }

    Values[Store.getPtr()] = Store.getValue();
    Stores.push_back(Store);
  }

  void promoteLoad(tile::LoadOp Load, ValueMap &Values) {
    FailureOr<TileAccess> Access = Analysis.getAccess(Load.getPtr());
    if (failed(Access) || !Analysis.isLocal(*Access))
      return;

    if (Load.getMask() || Load.getOther()) {
      Values.erase(Load.getPtr());
      return;
    }

    auto It = Values.find(Load.getPtr());
    if (It != Values.end() && It->second.getType() == Load.getResult().getType()) {
      Load.getResult().replaceAllUsesWith(It->second);
      markErase(Load.getOperation());
      return;
    }

    Value Stored = findStoredValueForAccess(Load, *Access);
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

  Value findStoredValueForAccess(tile::LoadOp Load, TileAccess LoadAccess) {
    for (tile::StoreOp Store : llvm::reverse(Stores)) {
      if (!Store->getBlock())
        continue;
      if (Store->getBlock() != Load->getBlock())
        continue;
      if (!Store->isBeforeInBlock(Load.getOperation()))
        continue;
      if (Store.getMask())
        continue;

      FailureOr<TileAccess> StoreAccess = Analysis.getAccess(Store.getPtr());
      if (failed(StoreAccess) || !Analysis.sameAddress(*StoreAccess, LoadAccess))
        continue;
      return Store.getValue();
    }
    return {};
  }

  void promoteAffineFor(affine::AffineForOp For, ValueMap &Values) {
    llvm::SetVector<Value> TouchedPointers;
    collectPromotablePointerUses(For.getOperation(), TouchedPointers);
    SmallVector<Value, 8> StoredPointers;
    collectStoredPointers(For.getOperation(), StoredPointers);

    SmallVector<Value, 4> CarriedPointers;
    SmallVector<Value, 4> InitValues;
    SmallVector<Value, 4> LoopYieldValues;
    for (Value Ptr : TouchedPointers) {
      auto It = Values.find(Ptr);
      if (It == Values.end())
        continue;
      if (!llvm::is_contained(StoredPointers, Ptr))
        continue;
      Value LoopYield = findLastStoreValueForPointer(For.getOperation(), Ptr);
      if (!LoopYield || LoopYield.getType() != It->second.getType())
        continue;
      CarriedPointers.push_back(Ptr);
      InitValues.push_back(It->second);
      LoopYieldValues.push_back(LoopYield);
    }

    if (CarriedPointers.empty()) {
      if (!StoredPointers.empty()) {
        for (Value Ptr : StoredPointers)
          Values.erase(Ptr);
        return;
      }
      ValueMap InnerValues = Values;
      promoteRegion(For.getRegion(), InnerValues);
      return;
    }

    IRRewriter Rewriter(For.getContext());
    unsigned OldResultCount = For.getNumResults();
    FailureOr<LoopLikeOpInterface> NewLoop = For.replaceWithAdditionalYields(
        Rewriter, InitValues,
        /*replaceInitOperandUsesInLoop=*/false,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument>) {
          return LoopYieldValues;
        });

    if (failed(NewLoop)) {
      for (Value Ptr : StoredPointers)
        Values.erase(Ptr);
      return;
    }

    auto NewFor = cast<affine::AffineForOp>((*NewLoop).getOperation());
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

    for (auto It : llvm::enumerate(CarriedPointers))
      Values[It.value()] = NewFor.getResult(OldResultCount + It.index());
    for (Value Ptr : StoredPointers) {
      if (!llvm::is_contained(CarriedPointers, Ptr))
        Values.erase(Ptr);
    }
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
    return "Forward simple local Tile IR memory through SSA values.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, func::FuncDialect,
                    tile::TileDialect>();
  }

  void runOnOperation() final {
    const TileAccessAnalysis &Analysis = getAnalysis<TileAccessAnalysis>();
    for (func::FuncOp Func : getOperation().getOps<func::FuncOp>()) {
      if (Func.isDeclaration())
        continue;
      TileMem2Reg(Func, Analysis).run();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftMem2RegPass() {
  return std::make_unique<TileLiftMem2RegPass>();
}

} // namespace tile_lift
