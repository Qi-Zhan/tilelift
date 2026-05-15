#include "TileLift/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"

#include <memory>
#include <optional>
#include <string>

using namespace mlir;

namespace tile_lift {
namespace {

enum class ReduceKind { Unknown, Sum, Max, Min };

static bool isShuffleCall(Operation &Op, StringRef *Mode = nullptr) {
  auto Call = dyn_cast<func::CallOp>(&Op);
  if (!Call)
    return false;
  StringRef Callee = Call.getCallee();
  if (!Callee.contains("__nvvm_shfl_sync"))
    return false;
  if (Mode) {
    if (Callee.contains("bfly"))
      *Mode = "bfly";
    else if (Callee.contains("down"))
      *Mode = "down";
    else if (Callee.contains("idx"))
      *Mode = "idx";
    else
      *Mode = "unknown";
  }
  return true;
}

static bool isWarpBarrierCall(Operation &Op) {
  auto Call = dyn_cast<func::CallOp>(&Op);
  return Call && Call.getCallee().contains("__nvvm_bar_warp_sync");
}

static std::optional<ReduceKind> reduceKindFor(Operation &Op) {
  if (isa<arith::AddFOp, arith::AddIOp>(&Op))
    return ReduceKind::Sum;
  if (auto Select = dyn_cast<arith::SelectOp>(&Op)) {
    Value TrueValue = Select.getTrueValue();
    Value FalseValue = Select.getFalseValue();
    if (auto Cmp = Select.getCondition().getDefiningOp<arith::CmpFOp>()) {
      Value Lhs = Cmp.getLhs();
      Value Rhs = Cmp.getRhs();
      switch (Cmp.getPredicate()) {
      case arith::CmpFPredicate::OLT:
      case arith::CmpFPredicate::OLE:
      case arith::CmpFPredicate::ULT:
      case arith::CmpFPredicate::ULE:
        if (TrueValue == Rhs && FalseValue == Lhs)
          return ReduceKind::Max;
        if (TrueValue == Lhs && FalseValue == Rhs)
          return ReduceKind::Min;
        break;
      case arith::CmpFPredicate::OGT:
      case arith::CmpFPredicate::OGE:
      case arith::CmpFPredicate::UGT:
      case arith::CmpFPredicate::UGE:
        if (TrueValue == Lhs && FalseValue == Rhs)
          return ReduceKind::Max;
        if (TrueValue == Rhs && FalseValue == Lhs)
          return ReduceKind::Min;
        break;
      default:
        break;
      }
    }
    if (auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>()) {
      Value Lhs = Cmp.getLhs();
      Value Rhs = Cmp.getRhs();
      switch (Cmp.getPredicate()) {
      case arith::CmpIPredicate::slt:
      case arith::CmpIPredicate::sle:
      case arith::CmpIPredicate::ult:
      case arith::CmpIPredicate::ule:
        if (TrueValue == Rhs && FalseValue == Lhs)
          return ReduceKind::Max;
        if (TrueValue == Lhs && FalseValue == Rhs)
          return ReduceKind::Min;
        break;
      case arith::CmpIPredicate::sgt:
      case arith::CmpIPredicate::sge:
      case arith::CmpIPredicate::ugt:
      case arith::CmpIPredicate::uge:
        if (TrueValue == Lhs && FalseValue == Rhs)
          return ReduceKind::Max;
        if (TrueValue == Rhs && FalseValue == Lhs)
          return ReduceKind::Min;
        break;
      default:
        break;
      }
    }
  }
  if (auto Call = dyn_cast<func::CallOp>(&Op)) {
    if (Call.getCallee().contains("fmax"))
      return ReduceKind::Max;
    if (Call.getCallee().contains("fmin"))
      return ReduceKind::Min;
  }
  if (isa<arith::MaximumFOp, arith::MaxSIOp, arith::MaxUIOp>(&Op))
    return ReduceKind::Max;
  if (isa<arith::MinimumFOp, arith::MinSIOp, arith::MinUIOp>(&Op))
    return ReduceKind::Min;
  return std::nullopt;
}

static StringRef reduceKindName(ReduceKind Kind) {
  switch (Kind) {
  case ReduceKind::Sum:
    return "sum";
  case ReduceKind::Max:
    return "max";
  case ReduceKind::Min:
    return "min";
  default:
    return "unknown";
  }
}

static void addUniqueString(SmallVectorImpl<std::string> &Items,
                            StringRef Item) {
  std::string Text = Item.str();
  if (!llvm::is_contained(Items, Text))
    Items.push_back(std::move(Text));
}

static std::optional<Value> memrefValueLoadedFrom(Operation *Def,
                                                  Value MemRef) {
  if (!Def)
    return std::nullopt;
  if (auto Load = dyn_cast<memref::LoadOp>(Def)) {
    if (Load.getMemRef() == MemRef)
      return Load.getResult();
  }
  if (auto Load = dyn_cast<affine::AffineLoadOp>(Def)) {
    if (Load.getMemRef() == MemRef)
      return Load.getResult();
  }
  if (auto If = dyn_cast<affine::AffineIfOp>(Def)) {
    for (Region &Region : If->getRegions()) {
      if (!Region.hasOneBlock())
        continue;
      auto Yield =
          dyn_cast<affine::AffineYieldOp>(Region.front().getTerminator());
      if (!Yield || Yield.getNumOperands() != 1)
        continue;
      if (auto Loaded = memrefValueLoadedFrom(
              Yield.getOperand(0).getDefiningOp(), MemRef))
        return Loaded;
    }
  }
  return std::nullopt;
}

static Value storeMemRef(Operation &Op) {
  if (auto Store = dyn_cast<memref::StoreOp>(Op))
    return Store.getMemRef();
  if (auto Store = dyn_cast<affine::AffineStoreOp>(Op))
    return Store.getMemRef();
  return {};
}

static Value storeValue(Operation &Op) {
  if (auto Store = dyn_cast<memref::StoreOp>(Op))
    return Store.getValue();
  if (auto Store = dyn_cast<affine::AffineStoreOp>(Op))
    return Store.getValue();
  return {};
}

static Value loadMemRef(Operation &Op) {
  if (auto Load = dyn_cast<memref::LoadOp>(Op))
    return Load.getMemRef();
  if (auto Load = dyn_cast<affine::AffineLoadOp>(Op))
    return Load.getMemRef();
  return {};
}

static Value loadResult(Operation &Op) {
  if (auto Load = dyn_cast<memref::LoadOp>(Op))
    return Load.getResult();
  if (auto Load = dyn_cast<affine::AffineLoadOp>(Op))
    return Load.getResult();
  return {};
}

static bool isWarpReduceOp(Operation *Op) {
  return Op && Op->getName().getStringRef() == "tt.warp.reduce";
}

static bool isBlockReduceOp(Operation *Op) {
  return Op && Op->getName().getStringRef() == "tt.block.reduce";
}

static Operation *recognizedReduceDef(Value Candidate) {
  Operation *Def = Candidate.getDefiningOp();
  if (!Def || !Def->hasAttr("tilelift.reduce"))
    return nullptr;
  if (isa<scf::WhileOp>(Def) || isWarpReduceOp(Def) || isBlockReduceOp(Def))
    return Def;
  return nullptr;
}

static SmallVector<Value> reduceInputs(Operation *Op) {
  if (auto While = dyn_cast<scf::WhileOp>(Op))
    return SmallVector<Value>(While.getInits().begin(), While.getInits().end());
  if (isWarpReduceOp(Op))
    return SmallVector<Value>(Op->getOperands().begin(),
                              Op->getOperands().end());
  if (isBlockReduceOp(Op))
    return SmallVector<Value>(Op->getOperands().begin(),
                              Op->getOperands().end());
  return {};
}

static bool isScalarMemRef(Value MemRef) {
  auto Type = dyn_cast<MemRefType>(MemRef.getType());
  return Type && Type.getRank() == 0;
}

static std::optional<unsigned>
beforeArgIndexForResult(ArrayRef<int> BeforeArgToResult, unsigned ResultIndex) {
  for (auto It : llvm::enumerate(BeforeArgToResult))
    if (It.value() == static_cast<int>(ResultIndex))
      return It.index();
  return std::nullopt;
}

static Operation *findInitialScalarMirrorStore(scf::WhileOp While,
                                               Value Scratch, Value Init) {
  for (Operation *Prev = While->getPrevNode(); Prev;
       Prev = Prev->getPrevNode()) {
    if (storeMemRef(*Prev) == Scratch)
      return storeValue(*Prev) == Init ? Prev : nullptr;
    if (loadMemRef(*Prev) == Scratch)
      return nullptr;
  }
  return nullptr;
}

static Operation *findBodyScalarMirrorStore(scf::WhileOp While, Value Scratch,
                                            Value StoredValue) {
  Operation *Found = nullptr;
  for (Operation &Op : While.getAfterBody()->without_terminator()) {
    if (storeMemRef(Op) != Scratch)
      continue;
    if (storeValue(Op) != StoredValue)
      return nullptr;
    if (Found)
      return nullptr;
    Found = &Op;
  }
  return Found;
}

static std::optional<unsigned> resolveScalarMirrorState(
    Value Candidate, scf::WhileOp While, ArrayRef<unsigned> ResultIndices,
    ArrayRef<int> BeforeArgToResult,
    const llvm::DenseMap<unsigned, unsigned> &ResultIndexToStateIndex,
    llvm::SmallDenseSet<Operation *, 8> &MirrorOps) {
  Operation *Load = Candidate.getDefiningOp();
  if (!Load || loadResult(*Load) != Candidate)
    return std::nullopt;

  Value Scratch = loadMemRef(*Load);
  if (!Scratch || !isScalarMemRef(Scratch))
    return std::nullopt;

  for (unsigned ResultIndex : ResultIndices) {
    std::optional<unsigned> BeforeArgIndex =
        beforeArgIndexForResult(BeforeArgToResult, ResultIndex);
    if (!BeforeArgIndex)
      continue;

    Value Init = While.getInits()[*BeforeArgIndex];
    Value StoredValue = While.getYieldOp().getResults()[*BeforeArgIndex];
    if (!findInitialScalarMirrorStore(While, Scratch, Init))
      continue;
    Operation *Store = findBodyScalarMirrorStore(While, Scratch, StoredValue);
    if (!Store)
      continue;

    auto StateIndex = ResultIndexToStateIndex.find(ResultIndex);
    if (StateIndex == ResultIndexToStateIndex.end())
      continue;
    MirrorOps.insert(Load);
    MirrorOps.insert(Store);
    return StateIndex->second;
  }
  return std::nullopt;
}

static bool rewriteWarpReduce(scf::WhileOp While) {
  if (!While->hasAttr("tilelift.reduce"))
    return false;

  auto Condition = While.getConditionOp();
  auto Yield = While.getYieldOp();
  if (!Condition || !Yield)
    return false;

  SmallVector<int, 4> BeforeArgToResult(While.getBeforeArguments().size(), -1);
  for (auto It : llvm::enumerate(Condition.getArgs())) {
    auto Arg = dyn_cast<BlockArgument>(It.value());
    if (!Arg || Arg.getOwner() != While.getBeforeBody())
      return false;
    BeforeArgToResult[Arg.getArgNumber()] = It.index();
  }

  llvm::SmallDenseSet<unsigned, 4> ReduceResults;
  for (Operation &Op : While.getAfterBody()->without_terminator()) {
    if (!reduceKindFor(Op))
      continue;
    for (Value Result : Op.getResults()) {
      for (auto It : llvm::enumerate(Yield.getResults())) {
        if (It.value() != Result)
          continue;
        unsigned BeforeArgIndex = It.index();
        if (BeforeArgIndex >= BeforeArgToResult.size())
          return false;
        int ResultIndex = BeforeArgToResult[BeforeArgIndex];
        if (ResultIndex < 0)
          return false;
        ReduceResults.insert(ResultIndex);
      }
    }
  }

  if (ReduceResults.empty())
    return false;

  SmallVector<unsigned, 4> ResultIndices(ReduceResults.begin(),
                                         ReduceResults.end());
  llvm::sort(ResultIndices);

  for (auto Result : llvm::enumerate(While.getResults())) {
    if (ReduceResults.contains(Result.index()))
      continue;
    if (!Result.value().use_empty())
      return false;
  }

  SmallVector<Value, 4> Srcs;
  SmallVector<Type, 4> ResultTypes;
  llvm::DenseMap<unsigned, unsigned> ResultIndexToStateIndex;
  for (unsigned ResultIndex : ResultIndices) {
    Value ConditionArg = Condition.getArgs()[ResultIndex];
    auto BeforeArg = dyn_cast<BlockArgument>(ConditionArg);
    if (!BeforeArg || BeforeArg.getOwner() != While.getBeforeBody())
      return false;
    Value Init = While.getInits()[BeforeArg.getArgNumber()];
    if (Init.getType() != While.getResult(ResultIndex).getType())
      return false;
    ResultIndexToStateIndex[ResultIndex] = Srcs.size();
    Srcs.push_back(Init);
    ResultTypes.push_back(While.getResult(ResultIndex).getType());
  }

  OpBuilder Builder(While);
  OperationState State(While.getLoc(), "tt.warp.reduce");
  State.addOperands(Srcs);
  State.addTypes(ResultTypes);
  State.addAttribute("mode", While->getAttr("tilelift.reduce.shuffle"));
  State.addAttribute("tilelift.reduce", While->getAttr("tilelift.reduce"));
  State.addAttribute("tilelift.reduce.kind",
                     While->getAttr("tilelift.reduce.kind"));
  State.addAttribute("tilelift.reduce.shuffle",
                     While->getAttr("tilelift.reduce.shuffle"));
  State.addRegion(std::make_unique<Region>());
  Operation *WarpReduce = Builder.create(State);
  auto cleanupFailure = [&]() {
    WarpReduce->erase();
    return false;
  };

  Region &Combiner = WarpReduce->getRegion(0);
  Combiner.push_back(new Block);
  Block &CombinerBody = Combiner.front();
  for (Type Ty : ResultTypes)
    CombinerBody.addArgument(Ty, While.getLoc());
  for (Type Ty : ResultTypes)
    CombinerBody.addArgument(Ty, While.getLoc());

  IRMapping Mapping;
  for (unsigned ResultIndex : ResultIndices) {
    unsigned StateIndex = ResultIndexToStateIndex[ResultIndex];
    Mapping.map(While.getAfterArguments()[ResultIndex],
                CombinerBody.getArgument(StateIndex));
  }

  llvm::SmallDenseSet<Operation *, 8> MirrorOps;

  for (Operation &Op : While.getAfterBody()->without_terminator()) {
    StringRef ShuffleMode;
    if (!isShuffleCall(Op, &ShuffleMode))
      continue;
    auto Call = cast<func::CallOp>(Op);
    if (Call->getNumResults() != 1 || Call.getNumOperands() < 2)
      continue;
    Value Shuffled = Call.getOperand(1);
    std::optional<unsigned> StateIndex;
    if (auto Arg = dyn_cast<BlockArgument>(Shuffled)) {
      if (Arg.getOwner() != While.getAfterBody())
        continue;
      auto It = ResultIndexToStateIndex.find(Arg.getArgNumber());
      if (It == ResultIndexToStateIndex.end())
        continue;
      StateIndex = It->second;
    } else {
      StateIndex = resolveScalarMirrorState(Shuffled, While, ResultIndices,
                                            BeforeArgToResult,
                                            ResultIndexToStateIndex, MirrorOps);
      if (!StateIndex)
        continue;
      if (Shuffled.getType() != CombinerBody.getArgument(*StateIndex).getType())
        return cleanupFailure();
      Mapping.map(Shuffled, CombinerBody.getArgument(*StateIndex));
    }
    if (!StateIndex)
      continue;
    Mapping.map(Call.getResult(0),
                CombinerBody.getArgument(ResultTypes.size() + *StateIndex));
  }

  SmallVector<Value, 4> ReturnValues;
  for (unsigned ResultIndex : ResultIndices) {
    unsigned BeforeArgIndex = 0;
    bool Found = false;
    for (auto It : llvm::enumerate(BeforeArgToResult)) {
      if (It.value() != static_cast<int>(ResultIndex))
        continue;
      BeforeArgIndex = It.index();
      Found = true;
      break;
    }
    if (!Found)
      return cleanupFailure();
    ReturnValues.push_back(Yield.getResults()[BeforeArgIndex]);
  }

  {
    OpBuilder::InsertionGuard Guard(Builder);
    Builder.setInsertionPointToStart(&CombinerBody);
    for (Operation &Op : While.getAfterBody()->without_terminator()) {
      if (isShuffleCall(Op) || isWarpBarrierCall(Op))
        continue;
      if (MirrorOps.contains(&Op))
        continue;
      if (storeMemRef(Op))
        return cleanupFailure();
      if (Value Result = loadResult(Op)) {
        if (std::optional<unsigned> StateIndex = resolveScalarMirrorState(
                Result, While, ResultIndices, BeforeArgToResult,
                ResultIndexToStateIndex, MirrorOps)) {
          if (Result.getType() !=
              CombinerBody.getArgument(*StateIndex).getType())
            return cleanupFailure();
          Mapping.map(Result, CombinerBody.getArgument(*StateIndex));
          continue;
        }
      }

      bool CanClone = true;
      for (Value Operand : Op.getOperands()) {
        if (Mapping.contains(Operand))
          continue;
        if (std::optional<unsigned> StateIndex = resolveScalarMirrorState(
                Operand, While, ResultIndices, BeforeArgToResult,
                ResultIndexToStateIndex, MirrorOps)) {
          if (Operand.getType() !=
              CombinerBody.getArgument(*StateIndex).getType())
            return cleanupFailure();
          Mapping.map(Operand, CombinerBody.getArgument(*StateIndex));
          continue;
        }
        auto Arg = dyn_cast<BlockArgument>(Operand);
        if (Arg && Arg.getOwner() == While.getAfterBody()) {
          CanClone = false;
          break;
        }
        Operation *Def = Operand.getDefiningOp();
        if (Def && Def->getBlock() == While.getAfterBody()) {
          CanClone = false;
          break;
        }
      }
      if (!CanClone)
        continue;
      if (loadMemRef(Op))
        return cleanupFailure();
      Builder.clone(Op, Mapping);
    }

    SmallVector<Value, 4> MappedReturns;
    for (Value ReturnValue : ReturnValues) {
      Value Mapped = Mapping.lookupOrNull(ReturnValue);
      if (!Mapped)
        return cleanupFailure();
      MappedReturns.push_back(Mapped);
    }
    OperationState ReturnState(While.getLoc(), "tt.reduce.return");
    ReturnState.addOperands(MappedReturns);
    Builder.create(ReturnState);
  }

  for (auto It : llvm::enumerate(ResultIndices))
    While.getResult(It.value())
        .replaceAllUsesWith(WarpReduce->getResult(It.index()));

  While.erase();
  return true;
}

static bool valueMayLoadFrom(Value Candidate, Value MemRef);

static Operation *singleResultIfYielding(Operation *Final) {
  if (Final->getNumResults() != 1)
    return nullptr;
  Operation *Parent = Final->getParentOp();
  if (!isa_and_nonnull<affine::AffineIfOp, scf::IfOp>(Parent) ||
      Parent->getNumResults() != 1)
    return nullptr;

  for (OpOperand &Use : Final->getResult(0).getUses()) {
    Operation *User = Use.getOwner();
    if (!isa<affine::AffineYieldOp, scf::YieldOp>(User) ||
        User->getParentOp() != Parent)
      return nullptr;
  }
  return Parent;
}

static Operation *createBlockReduceForFinal(Operation *Partial,
                                            Operation *Final) {
  Operation *InsertionPoint = singleResultIfYielding(Final);
  if (!InsertionPoint)
    InsertionPoint = Final;

  OpBuilder Builder(InsertionPoint);
  OperationState State(InsertionPoint->getLoc(), "tt.block.reduce");
  State.addOperands(Partial->getOperands());
  State.addTypes(Partial->getResultTypes());
  State.addAttributes(Partial->getAttrs());
  State.addRegion(std::make_unique<Region>());
  Operation *BlockReduce = Builder.create(State);
  IRMapping Mapping;
  Partial->getRegion(0).cloneInto(&BlockReduce->getRegion(0), Mapping);
  BlockReduce->removeAttr("tilelift.reduce.block_partial");
  if (Final->hasAttr("tilelift.reduce.block_final"))
    BlockReduce->setAttr("tilelift.reduce.block_final",
                         Final->getAttr("tilelift.reduce.block_final"));
  return BlockReduce;
}

static bool collectOnlyStoresTo(Operation *Op, Value Scratch,
                                SmallVectorImpl<Operation *> &Stores) {
  for (Value Result : Op->getResults()) {
    for (OpOperand &Use : Result.getUses()) {
      Operation *User = Use.getOwner();
      if (storeMemRef(*User) != Scratch || storeValue(*User) != Result)
        return false;
      Stores.push_back(User);
    }
  }
  return true;
}

static bool sameReduceShape(Operation *Partial, Operation *Final) {
  if (Partial->getNumOperands() != Final->getNumOperands() ||
      Partial->getNumResults() != Final->getNumResults())
    return false;
  if (Partial->getAttr("tilelift.reduce.kind") !=
          Final->getAttr("tilelift.reduce.kind") ||
      Partial->getAttr("tilelift.reduce.shuffle") !=
          Final->getAttr("tilelift.reduce.shuffle"))
    return false;
  return true;
}

static bool mergeBlockReduce(Operation *Partial, Operation *Final,
                             Value Scratch) {
  if (!isWarpReduceOp(Partial) || !isWarpReduceOp(Final))
    return false;
  if (!Partial->hasAttr("tilelift.reduce.block_partial") ||
      !Final->hasAttr("tilelift.reduce.block_final"))
    return false;
  if (!sameReduceShape(Partial, Final))
    return false;

  SmallVector<Operation *, 4> PartialStores;
  if (!collectOnlyStoresTo(Partial, Scratch, PartialStores))
    return false;

  Operation *YieldingIf = singleResultIfYielding(Final);
  Operation *BlockReduce = createBlockReduceForFinal(Partial, Final);

  if (YieldingIf) {
    YieldingIf->getResult(0).replaceAllUsesWith(BlockReduce->getResult(0));
  } else {
    Final->replaceAllUsesWith(BlockReduce);
  }

  for (Operation *Store : PartialStores)
    Store->erase();
  if (YieldingIf) {
    YieldingIf->erase();
  } else {
    Final->erase();
  }
  if (!Partial->use_empty())
    return false;
  Partial->erase();
  return true;
}

static bool mergeBlockReductions(ModuleOp Module) {
  llvm::DenseMap<Value, Operation *> PartialForScratch;
  Module.walk([&](Operation *Op) {
    if (!Op->hasAttr("tilelift.reduce.block_partial"))
      return;
    Value Scratch = storeMemRef(*Op);
    Value Stored = storeValue(*Op);
    if (!Scratch || !Stored)
      return;
    Operation *Partial = recognizedReduceDef(Stored);
    if (!Partial || !isWarpReduceOp(Partial))
      return;
    if (PartialForScratch.contains(Scratch) &&
        PartialForScratch[Scratch] != Partial)
      return;
    PartialForScratch[Scratch] = Partial;
  });

  SmallVector<std::tuple<Operation *, Operation *, Value>, 4> Merges;
  Module.walk([&](Operation *Op) {
    if (!isWarpReduceOp(Op) || !Op->hasAttr("tilelift.reduce.block_final"))
      return;
    for (auto It : PartialForScratch) {
      Value Scratch = It.first;
      Operation *Partial = It.second;
      for (Value Input : reduceInputs(Op)) {
        if (!valueMayLoadFrom(Input, Scratch))
          continue;
        Merges.emplace_back(Partial, Op, Scratch);
        return;
      }
    }
  });

  bool Changed = false;
  for (auto [Partial, Final, Scratch] : Merges) {
    if (!Partial || !Final || Partial->getBlock() == nullptr ||
        Final->getBlock() == nullptr)
      continue;
    Changed |= mergeBlockReduce(Partial, Final, Scratch);
  }
  return Changed;
}

static bool isZeroConstant(Value Value) {
  auto Constant = Value.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return false;
  Attribute Attr = Constant.getValue();
  if (auto Integer = dyn_cast<IntegerAttr>(Attr))
    return Integer.getValue().isZero();
  return false;
}

static bool foldBlockReduceBroadcasts(ModuleOp Module) {
  SmallVector<func::CallOp, 4> Broadcasts;
  Module.walk([&](func::CallOp Call) {
    StringRef Mode;
    if (!isShuffleCall(*Call, &Mode) || Mode != "idx")
      return;
    if (Call.getNumResults() != 1 || Call.getNumOperands() < 3)
      return;
    if (!isZeroConstant(Call.getOperand(2)))
      return;
    if (!isBlockReduceOp(Call.getOperand(1).getDefiningOp()))
      return;
    Broadcasts.push_back(Call);
  });

  for (func::CallOp Call : Broadcasts) {
    Call.getResult(0).replaceAllUsesWith(Call.getOperand(1));
    Call.erase();
  }
  return !Broadcasts.empty();
}

static bool eraseEmptyAffineIfs(ModuleOp Module) {
  SmallVector<affine::AffineIfOp, 4> EmptyIfs;
  Module.walk([&](affine::AffineIfOp If) {
    if (If.getNumResults() != 0)
      return;
    if (!If.getThenRegion().hasOneBlock())
      return;
    if (!If.getThenRegion().front().without_terminator().empty())
      return;
    if (If.hasElse() &&
        (!If.getElseRegion().hasOneBlock() ||
         !If.getElseRegion().front().without_terminator().empty()))
      return;
    EmptyIfs.push_back(If);
  });

  for (affine::AffineIfOp If : EmptyIfs)
    If.erase();
  return !EmptyIfs.empty();
}

static bool eraseTemporaryReduceAttrs(ModuleOp Module) {
  bool Changed = false;
  Module.walk([&](Operation *Op) {
    for (StringRef AttrName :
         {"tilelift.reduce", "tilelift.reduce.kind", "tilelift.reduce.shuffle",
          "tilelift.reduce.block_partial", "tilelift.reduce.block_input",
          "tilelift.reduce.block_final"}) {
      if (Op->removeAttr(AttrName))
        Changed = true;
    }
  });
  return Changed;
}

static bool valueMayLoadFrom(Value Candidate, Value MemRef) {
  Operation *Def = Candidate.getDefiningOp();
  if (!Def)
    return false;
  if (loadMemRef(*Def) == MemRef)
    return true;
  if (auto If = dyn_cast<affine::AffineIfOp>(Def)) {
    auto Result = dyn_cast<OpResult>(Candidate);
    if (!Result)
      return false;
    unsigned ResultNumber = Result.getResultNumber();
    for (Region &Region : If->getRegions()) {
      if (!Region.hasOneBlock())
        continue;
      auto Yield =
          dyn_cast<affine::AffineYieldOp>(Region.front().getTerminator());
      if (!Yield)
        continue;
      if (ResultNumber < Yield.getNumOperands() &&
          valueMayLoadFrom(Yield.getOperand(ResultNumber), MemRef))
        return true;
    }
  }
  if (auto If = dyn_cast<scf::IfOp>(Def)) {
    auto Result = dyn_cast<OpResult>(Candidate);
    if (!Result)
      return false;
    unsigned ResultNumber = Result.getResultNumber();
    for (Region &Region : If->getRegions()) {
      if (!Region.hasOneBlock())
        continue;
      auto Yield = dyn_cast<scf::YieldOp>(Region.front().getTerminator());
      if (!Yield)
        continue;
      if (ResultNumber < Yield.getNumOperands() &&
          valueMayLoadFrom(Yield.getOperand(ResultNumber), MemRef))
        return true;
    }
  }
  return false;
}

class TileLiftLiftReductionsPass
    : public PassWrapper<TileLiftLiftReductionsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftLiftReductionsPass)

  StringRef getArgument() const final { return "tilelift-lift-reductions"; }

  StringRef getDescription() const final {
    return "Lift shuffle reductions before cpuify.";
  }

  void runOnOperation() final {
    ModuleOp Module = getOperation();
    bool Changed = false;

    Module.walk([&](scf::WhileOp While) {
      if (While.getBefore().empty() || While.getAfter().empty())
        return;

      Block &After = While.getAfter().front();
      if (!After.getTerminator() || !isa<scf::YieldOp>(After.getTerminator()))
        return;

      SmallVector<std::string, 2> ShuffleModes;
      SmallVector<std::string, 2> ReduceKinds;
      for (Operation &Op : After.without_terminator()) {
        StringRef ShuffleMode = "unknown";
        if (isShuffleCall(Op, &ShuffleMode)) {
          addUniqueString(ShuffleModes, ShuffleMode);
          continue;
        }
        if (std::optional<ReduceKind> Kind = reduceKindFor(Op))
          addUniqueString(ReduceKinds, reduceKindName(*Kind));
      }
      if (ShuffleModes.empty() || ReduceKinds.empty())
        return;

      std::string KindText = llvm::join(ReduceKinds, ",");
      std::string ModeText = llvm::join(ShuffleModes, ",");
      While->setAttr("tilelift.reduce",
                     StringAttr::get(While.getContext(), KindText));
      While->setAttr("tilelift.reduce.shuffle",
                     StringAttr::get(While.getContext(), ModeText));
      While->setAttr("tilelift.reduce.kind",
                     StringAttr::get(While.getContext(), KindText));
      Changed = true;
    });

    SmallVector<scf::WhileOp, 8> Rewrites;
    Module.walk([&](scf::WhileOp While) {
      if (While->hasAttr("tilelift.reduce"))
        Rewrites.push_back(While);
    });
    for (scf::WhileOp While : Rewrites)
      Changed |= rewriteWarpReduce(While);

    llvm::DenseMap<Value, SmallVector<Operation *, 4>> PartialStores;
    Module.walk([&](Operation *Op) {
      Value MemRef = storeMemRef(*Op);
      Value Stored = storeValue(*Op);
      if (!MemRef || !Stored)
        return;
      Operation *Reduce = recognizedReduceDef(Stored);
      if (!Reduce)
        return;
      PartialStores[MemRef].push_back(Op);
      Reduce->setAttr("tilelift.reduce.block_partial",
                      UnitAttr::get(Op->getContext()));
      Op->setAttr("tilelift.reduce.block_partial",
                  UnitAttr::get(Op->getContext()));
      Changed = true;
    });

    Module.walk([&](Operation *Op) {
      Value MemRef = loadMemRef(*Op);
      if (!MemRef || PartialStores.find(MemRef) == PartialStores.end())
        return;
      Op->setAttr("tilelift.reduce.block_input",
                  UnitAttr::get(Op->getContext()));
      Changed = true;
    });

    Module.walk([&](Operation *Op) {
      if (!Op->hasAttr("tilelift.reduce"))
        return;
      for (auto It : PartialStores) {
        Value Scratch = It.first;
        for (Value Init : reduceInputs(Op)) {
          if (!valueMayLoadFrom(Init, Scratch))
            continue;
          Op->setAttr("tilelift.reduce.block_final",
                      UnitAttr::get(Op->getContext()));
          Changed = true;
          return;
        }
      }
    });

    Changed |= mergeBlockReductions(Module);
    Changed |= foldBlockReduceBroadcasts(Module);
    Changed |= eraseEmptyAffineIfs(Module);
    Changed |= eraseTemporaryReduceAttrs(Module);

    if (!Changed)
      return;
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftLiftReductionsPass() {
  return std::make_unique<TileLiftLiftReductionsPass>();
}

} // namespace tile_lift
