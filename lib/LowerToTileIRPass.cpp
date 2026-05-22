#include "TileLift/Passes.h"

#include "TileLift/AffineBoundAnalysis.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>

using namespace mlir;

namespace tile_lift {
namespace {

// Lowering invariant:
// A thread context is represented as a ranked tile tensor domain. Each original
// thread instance maps to one element of that tensor, so a 2-D context becomes
// an i x j tile. Values that depend on thread coordinates are lifted from
// scalar SSA values to pointwise tensor values over the current context shape.
// This pass only performs this semantic lifting; access, dot, layout and other
// higher-level optimizations are expected to be recovered by later passes.

struct ThreadContext {
  Operation *Scope;
  SmallVector<std::pair<int64_t, int64_t>, 4> Bounds;
  SmallVector<Value, 4> IVs;
  SmallVector<Value, 4> Coordinates;
  Value LaneIndex;
  unsigned LaneAxis = 0;
};

struct LoweredAffineBound {
  AffineMap Map;
  SmallVector<Value, 4> Operands;
  AffineMap RuntimeMap;
  SmallVector<Value, 4> RuntimeOperands;
};

struct LinearIndexTerm {
  Value Val;
  int64_t Coeff = 0;
  bool Varying = false;
};

struct LinearIndexForm {
  SmallVector<LinearIndexTerm, 4> Terms;
  int64_t Constant = 0;
};

static bool isTileScalarType(Type Ty) { return !isa<ShapedType>(Ty); }

static constexpr int64_t kCudaMaxThreadsPerBlock = 1024;

static std::optional<ArrayRef<int64_t>> rankedShape(Type Ty) {
  if (auto Tensor = dyn_cast<RankedTensorType>(Ty))
    return Tensor.getShape();
  return std::nullopt;
}

static Type elementTypeOrSelf(Type Ty) {
  if (auto Shaped = dyn_cast<ShapedType>(Ty))
    return Shaped.getElementType();
  return Ty;
}

static FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>>
constantParallelBounds(affine::AffineParallelOp Parallel) {
  AffineMap LowerMap = Parallel.getLowerBoundsMap();
  AffineMap UpperMap = Parallel.getUpperBoundsMap();

  if (LowerMap.getNumResults() != Parallel.getIVs().size() ||
      UpperMap.getNumResults() != Parallel.getIVs().size())
    return failure();

  SmallVector<std::pair<int64_t, int64_t>, 4> Bounds;
  for (auto It : llvm::seq<unsigned>(0, Parallel.getIVs().size())) {
    auto Lower = LowerMap.getResult(It).dyn_cast<AffineConstantExpr>();
    auto Upper = UpperMap.getResult(It).dyn_cast<AffineConstantExpr>();
    if (!Lower || !Upper)
      return failure();
    Bounds.push_back({Lower.getValue(), Upper.getValue()});
  }
  return Bounds;
}

class TileLowerer {
public:
  explicit TileLowerer(func::FuncOp Func, int64_t DynamicThreadUpper)
      : Func(Func), Builder(Func), DynamicThreadUpper(DynamicThreadUpper) {}

  LogicalResult run() {
    initializeArguments();
    if (failed(executeRegion(Func.getBody())))
      return failure();
    eraseRoots();
    rewriteFunctionArgumentPointers();
    return success();
  }

private:
  void initializeArguments() {
    Builder.setInsertionPointToStart(&Func.front());
    for (BlockArgument Arg : Func.getArguments()) {
      if (auto MemRefTy = dyn_cast<MemRefType>(Arg.getType())) {
        Type PtrTy =
            tile::PointerType::get(Func.getContext(), MemRefTy.getElementType());
        auto Ptr = Builder.create<tile::MakePtrOp>(Func.getLoc(), PtrTy);
        Ptr->setAttr("tile.source_arg",
                     Builder.getI32IntegerAttr(Arg.getArgNumber()));
        bindValue(Arg, Ptr.getResult());
        ArgumentPointers.push_back({Arg.getArgNumber(), Ptr});
        continue;
      }
      bindValue(Arg, Arg);
    }
  }

  LogicalResult executeRegion(Region &Region) {
    if (!Region.hasOneBlock())
      return Region.getParentOp()->emitError(
          "tilelift lower currently requires single-block regions");
    return executeBlock(Region.front());
  }

  LogicalResult executeBlock(Block &Block) {
    for (Operation &Op : llvm::make_early_inc_range(Block.without_terminator())) {
      alignInsertionPointBefore(Op);
      if (failed(executeOperation(Op)))
        return failure();
    }
    return success();
  }

  void alignInsertionPointBefore(Operation &Op) {
    if (Op.getBlock() != Builder.getInsertionBlock())
      return;
    auto InsertIt = Builder.getInsertionPoint();
    if (InsertIt == Builder.getInsertionBlock()->end())
      return;
    Operation *InsertOp = &*InsertIt;
    if (InsertOp == &Op || InsertOp->isBeforeInBlock(&Op))
      Builder.setInsertionPoint(&Op);
  }

  LogicalResult executeOperation(Operation &Op) {
    return llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
        .Case<affine::AffineParallelOp>(
            [&](auto Parallel) { return executeAffineParallel(Parallel); })
        .Case<affine::AffineForOp>(
            [&](auto For) { return executeAffineFor(For); })
        .Case<affine::AffineIfOp>(
            [&](auto If) { return executeAffineIf(If); })
        .Case<affine::AffineApplyOp>(
            [&](auto Apply) { return executeAffineApply(Apply); })
        .Case<scf::ForOp>([&](auto For) { return executeScfFor(For); })
        .Case<scf::IfOp>([&](auto If) { return executeScfIf(If); })
        .Case<scf::ParallelOp>(
            [&](auto Parallel) { return executeScfParallel(Parallel); })
        .Case<scf::WhileOp>([&](auto While) { return executeScfWhile(While); })
        .Case<memref::AllocaScopeOp>(
            [&](auto Scope) { return executeAllocaScope(Scope); })
        .Default([&](Operation *Leaf) { return executeLeaf(*Leaf); });
  }

  LogicalResult executeAllocaScope(memref::AllocaScopeOp Scope) {
    if (Scope.getNumResults() != 0)
      return executeUnsupported(Scope);

    OpBuilder::InsertionGuard Guard(Builder);
    if (failed(executeRegion(Scope.getBodyRegion())))
      return failure();

    EraseRoots.push_back(Scope.getOperation());
    EraseRootSet.insert(Scope.getOperation());
    return success();
  }

  LogicalResult executeAffineParallel(affine::AffineParallelOp Parallel) {
    FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>> Bounds =
        lowerParallelBounds(Parallel);
    if (failed(Bounds))
      return failure();

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == Parallel->getBlock())
      Builder.setInsertionPoint(Parallel);

    ThreadContext Context;
    Context.Scope = Parallel.getOperation();
    Context.Bounds = std::move(*Bounds);

    for (auto It : llvm::enumerate(Parallel.getIVs())) {
      BlockArgument IV = It.value();
      Value Coordinate = emitDomainCoordinate(
          Parallel.getLoc(), IV.getType(), Context.Bounds, It.index(), *Parallel);
      bindValue(IV, Coordinate);
      Context.IVs.push_back(IV);
      Context.Coordinates.push_back(Coordinate);
    }
    // Polygeist emits gpu_kernel.thread operands in CUDA threadIdx.x/y/z order.
    // For the current tile model, warp lane reductions are represented only when
    // lane is expressible by threadIdx.x, i.e. the first thread context axis.
    Context.LaneIndex = Context.Coordinates.front();
    Context.LaneAxis = 0;

    ContextStack.push_back(std::move(Context));
    std::optional<Value> SavedMask = CurrentMask;
    if (std::optional<Value> RuntimeMask = emitParallelRuntimeMask(Parallel))
      CurrentMask =
          combinePredicates(Parallel.getLoc(), CurrentMask, *RuntimeMask);
    if (failed(executeRegion(Parallel.getRegion())))
      return failure();
    CurrentMask = SavedMask;
    for (Value IV : ContextStack.back().IVs)
      ValueMap.erase(IV);
    ContextStack.pop_back();

    EraseRoots.push_back(Parallel.getOperation());
    EraseRootSet.insert(Parallel.getOperation());
    return success();
  }

  LogicalResult executeScfParallel(scf::ParallelOp Parallel) {
    FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>> Bounds =
        lowerScfParallelBounds(Parallel);
    if (failed(Bounds))
      return failure();

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == Parallel->getBlock())
      Builder.setInsertionPoint(Parallel);

    ThreadContext Context;
    Context.Scope = Parallel.getOperation();
    Context.Bounds = std::move(*Bounds);

    for (auto It : llvm::enumerate(Parallel.getInductionVars())) {
      Value IV = It.value();
      Value Coordinate = emitDomainCoordinate(
          Parallel.getLoc(), IV.getType(), Context.Bounds, It.index(), *Parallel);
      bindValue(IV, Coordinate);
      Context.IVs.push_back(IV);
      Context.Coordinates.push_back(Coordinate);
    }
    Context.LaneIndex = Context.Coordinates.front();
    Context.LaneAxis = 0;

    ContextStack.push_back(std::move(Context));
    std::optional<Value> SavedMask = CurrentMask;
    if (failed(executeRegion(Parallel.getRegion())))
      return failure();
    CurrentMask = SavedMask;
    for (Value IV : ContextStack.back().IVs)
      ValueMap.erase(IV);
    ContextStack.pop_back();

    EraseRoots.push_back(Parallel.getOperation());
    EraseRootSet.insert(Parallel.getOperation());
    return success();
  }

  FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>>
  lowerScfParallelBounds(scf::ParallelOp Parallel) {
    if (Parallel.getNumReductions() != 0)
      return Parallel.emitError(
          "tilelift lower does not support scf.parallel reductions");

    if (Parallel.getLowerBound().size() != Parallel.getInductionVars().size() ||
        Parallel.getUpperBound().size() != Parallel.getInductionVars().size() ||
        Parallel.getStep().size() != Parallel.getInductionVars().size())
      return Parallel.emitError(
          "tilelift lower requires one scf.parallel bound per IV");

    SmallVector<std::pair<int64_t, int64_t>, 4> Bounds;
    for (auto It : llvm::seq<unsigned>(0, Parallel.getInductionVars().size())) {
      Value Lower = materializeLoopBound(Parallel.getLowerBound()[It], *Parallel);
      Value Upper = materializeLoopBound(Parallel.getUpperBound()[It], *Parallel);
      Value Step = materializeLoopBound(Parallel.getStep()[It], *Parallel);

      std::optional<int64_t> LowerValue = constantIntValue(Lower);
      std::optional<int64_t> UpperValue = constantIntValue(Upper);
      std::optional<int64_t> StepValue = constantIntValue(Step);
      if (!LowerValue || !UpperValue || !StepValue)
        return Parallel.emitError(
            "tilelift lower requires statically bounded scf.parallel");
      if (*StepValue != 1)
        return Parallel.emitError(
            "tilelift lower requires unit-step scf.parallel");
      if (*UpperValue <= *LowerValue)
        return Parallel.emitError(
            "tilelift lower requires positive scf.parallel bounds");
      Bounds.push_back({*LowerValue, *UpperValue});
    }
    return Bounds;
  }

  FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>>
  lowerParallelBounds(affine::AffineParallelOp Parallel) {
    FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>> ConstantBounds =
        constantParallelBounds(Parallel);
    if (succeeded(ConstantBounds))
      return ConstantBounds;

    AffineMap LowerMap = Parallel.getLowerBoundsMap();
    AffineMap UpperMap = Parallel.getUpperBoundsMap();
    if (LowerMap.getNumResults() != Parallel.getIVs().size() ||
        UpperMap.getNumResults() != Parallel.getIVs().size())
      return Parallel.emitError(
          "tilelift lower requires one affine.parallel bound per IV");

    SmallVector<std::pair<int64_t, int64_t>, 4> Bounds;
    for (auto It : llvm::seq<unsigned>(0, Parallel.getIVs().size())) {
      auto Lower = LowerMap.getResult(It).dyn_cast<AffineConstantExpr>();
      if (!Lower)
        return Parallel.emitError(
            "tilelift lower currently requires constant affine.parallel lower "
            "bounds");

      AffineMap OneResultUpper =
          AffineMap::get(UpperMap.getNumDims(), UpperMap.getNumSymbols(),
                         UpperMap.getResult(It));
      auto LookupValueBounds = [&](Value V) { return integerBoundsForValue(V); };
      FailureOr<AffineBoundResult> UpperBound = analyzeAffineBound(
          OneResultUpper, Parallel.getUpperBoundsOperands(), LookupValueBounds);
      if (failed(UpperBound) || UpperBound->Map.getNumInputs() != 0 ||
          UpperBound->Map.getNumResults() != 1) {
        if (std::optional<int64_t> DynamicUpper =
                dynamicThreadPhysicalUpper(Parallel, It, Lower.getValue())) {
          Bounds.push_back({Lower.getValue(), *DynamicUpper});
          continue;
        }
        return Parallel.emitError(
            "tilelift lower requires statically bounded affine.parallel upper "
            "bounds");
      }
      auto Upper = UpperBound->Map.getResult(0).dyn_cast<AffineConstantExpr>();
      if (!Upper) {
        if (std::optional<int64_t> DynamicUpper =
                dynamicThreadPhysicalUpper(Parallel, It, Lower.getValue())) {
          Bounds.push_back({Lower.getValue(), *DynamicUpper});
          continue;
        }
        return Parallel.emitError(
            "tilelift lower requires statically bounded affine.parallel upper "
            "bounds");
      }
      if (Upper.getValue() <= Lower.getValue())
        return Parallel.emitError(
            "tilelift lower requires positive affine.parallel bounds");
      Bounds.push_back({Lower.getValue(), Upper.getValue()});
    }
    return Bounds;
  }

  std::optional<int64_t>
  dynamicThreadPhysicalUpper(affine::AffineParallelOp Parallel, unsigned Dim,
                             int64_t Lower) const {
    if (Parallel.getIVs().size() != 1 || Dim != 0 || Lower != 0)
      return std::nullopt;
    ArrayRef<int64_t> Steps = Parallel.getSteps();
    if (Steps.size() != Parallel.getIVs().size() || Steps[Dim] != 1)
      return std::nullopt;
    if (auto Threads = Func->getAttrOfType<IntegerAttr>("tile.block_threads")) {
      int64_t Value = Threads.getInt();
      if (Value > 0)
        return Value;
    }
    return DynamicThreadUpper > 0 ? DynamicThreadUpper
                                  : kCudaMaxThreadsPerBlock;
  }

  std::optional<Value> emitParallelRuntimeMask(
      affine::AffineParallelOp Parallel) {
    AffineMap UpperMap = Parallel.getUpperBoundsMap();
    std::optional<Value> Mask;
    for (auto It : llvm::enumerate(Parallel.getIVs())) {
      AffineExpr UpperExpr = UpperMap.getResult(It.index());
      if (UpperExpr.isa<AffineConstantExpr>())
        continue;
      Value RuntimeUpper = emitAffineExpr(
          Parallel.getLoc(), UpperExpr, Parallel.getUpperBoundsOperands(),
          UpperMap.getNumDims(), *Parallel);
      Value Coordinate = ContextStack.back().Coordinates[It.index()];
      coerceBinaryOperands(Parallel.getLoc(), Coordinate, RuntimeUpper,
                           *Parallel);
      Value Active = Builder.create<arith::CmpIOp>(
          Parallel.getLoc(), arith::CmpIPredicate::slt, Coordinate,
          RuntimeUpper);
      Mask = combinePredicates(Parallel.getLoc(), Mask, Active);
    }
    return Mask;
  }

  LogicalResult executeAffineIf(affine::AffineIfOp If) {
    if (ContextStack.empty()) {
      if (If.hasElse() || If.getNumResults() != 0)
        return executeScalarAffineIf(If);
      if (If.hasElse() || If.getNumResults() != 0)
        return If.emitError(
            "tilelift lower requires affine.if in a thread context");
      OpBuilder::InsertionGuard Guard(Builder);
      if (Builder.getInsertionBlock() == If->getBlock())
        Builder.setInsertionPoint(If);
      if (failed(executeRegion(If.getThenRegion())))
        return failure();
      EraseRoots.push_back(If.getOperation());
      EraseRootSet.insert(If.getOperation());
      return success();
    }

    OpBuilder::InsertionGuard Guard(Builder);
    Value Mask =
        emitMask(If.getLoc(), If.getIntegerSet(), If.getOperands(), *If);

    if (If.hasElse() && If.getNumResults() == 0) {
      std::optional<Value> SavedMask = CurrentMask;
      CurrentMask = combinePredicates(If.getLoc(), SavedMask, Mask);

      if (failed(executeRegion(If.getThenRegion())))
        return failure();

      Value True = Builder.create<arith::ConstantOp>(
          If.getLoc(), Builder.getI1Type(), Builder.getBoolAttr(true));
      if (auto Shape = rankedShape(Mask.getType()))
        True = coerceToShape(If.getLoc(), True, *Shape, *If);
      Value ElseCondition =
          Builder.create<arith::XOrIOp>(If.getLoc(), Mask, True);
      CurrentMask = combinePredicates(If.getLoc(), SavedMask, ElseCondition);
      if (failed(executeRegion(If.getElseRegion())))
        return failure();

      CurrentMask = SavedMask;
      EraseRoots.push_back(If.getOperation());
      EraseRootSet.insert(If.getOperation());
      return success();
    }

    if (If.hasElse()) {
      if (If.getNumResults() != 1)
        return executeUnsupported(If);
      if (!If.getThenRegion().hasOneBlock() || !If.getElseRegion().hasOneBlock())
        return executeUnsupported(If);

      auto ThenYield = dyn_cast<affine::AffineYieldOp>(
          If.getThenRegion().front().getTerminator());
      auto ElseYield = dyn_cast<affine::AffineYieldOp>(
          If.getElseRegion().front().getTerminator());
      if (!ThenYield || !ElseYield || ThenYield.getNumOperands() != 1 ||
          ElseYield.getNumOperands() != 1)
        return executeUnsupported(If);

      std::optional<Value> SavedMask = CurrentMask;
      CurrentMask = combinePredicates(If.getLoc(), SavedMask, Mask);

      if (failed(executeRegion(If.getThenRegion())))
        return failure();
      Value ThenValue = materializeOperand(ThenYield.getOperand(0), *If);

      CurrentMask = SavedMask;
      if (failed(executeRegion(If.getElseRegion())))
        return failure();
      Value ElseValue = materializeOperand(ElseYield.getOperand(0), *If);

      coerceBinaryOperands(If.getLoc(), ThenValue, ElseValue, *If);
      if (auto Shape = rankedShape(ThenValue.getType()))
        Mask = coerceToShape(If.getLoc(), Mask, *Shape, *If);

      Value Result =
          Builder.create<arith::SelectOp>(If.getLoc(), Mask, ThenValue, ElseValue);
      bindValue(If.getResult(0), Result);
      CurrentMask = SavedMask;

      EraseRoots.push_back(If.getOperation());
      EraseRootSet.insert(If.getOperation());
      return success();
    }

    std::optional<Value> SavedMask = CurrentMask;
    CurrentMask = combinePredicates(If.getLoc(), SavedMask, Mask);

    if (failed(executeRegion(If.getThenRegion())))
      return failure();
    CurrentMask = SavedMask;

    EraseRoots.push_back(If.getOperation());
    EraseRootSet.insert(If.getOperation());
    return success();
  }

  LogicalResult executeAffineApply(affine::AffineApplyOp Apply) {
    AffineMap Map = Apply.getAffineMap();
    if (Map.getNumResults() != 1)
      return executeUnsupported(Apply);

    Value Result =
        emitAffineExpr(Apply.getLoc(), Map.getResult(0), Apply.getOperands(),
                       Map.getNumDims(), *Apply);
    bindValue(Apply.getResult(), Result);
    EraseRoots.push_back(Apply.getOperation());
    EraseRootSet.insert(Apply.getOperation());
    return success();
  }

  LogicalResult executeAffineFor(affine::AffineForOp For) {
    if (affineBoundHasThreadDependentOperand(For.getLowerBoundOperands(), *For))
      return executeNormalizedAffineFor(For);

    LoweredAffineBound LowerBound = lowerAffineLoopBound(
        For.getLowerBoundMap(), For.getLowerBoundOperands(), *For,
        /*AllowRuntimeMask=*/false);
    LoweredAffineBound UpperBound = lowerAffineLoopBound(
        For.getUpperBoundMap(), For.getUpperBoundOperands(), *For,
        /*AllowRuntimeMask=*/true);

    SmallVector<Value, 4> Inits = lowerLoopInits(For.getInits(), *For);

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == For->getBlock())
      Builder.setInsertionPoint(For);

    affine::AffineForOp NewFor;
    if (Inits.empty()) {
      NewFor = Builder.create<affine::AffineForOp>(
          For.getLoc(), LowerBound.Operands, LowerBound.Map,
          UpperBound.Operands, UpperBound.Map, For.getStep());
    } else {
      NewFor = Builder.create<affine::AffineForOp>(
          For.getLoc(), LowerBound.Operands, LowerBound.Map,
          UpperBound.Operands, UpperBound.Map, For.getStep(), Inits);
    }

    SmallVector<std::pair<Value, std::optional<Value>>, 4> SavedBindings;
    saveBinding(For.getInductionVar(), SavedBindings);
    bindValue(For.getInductionVar(), NewFor.getInductionVar());
    for (auto It :
         llvm::zip_equal(For.getRegionIterArgs(), NewFor.getRegionIterArgs())) {
      saveBinding(std::get<0>(It), SavedBindings);
      bindValue(std::get<0>(It), std::get<1>(It));
    }

    std::optional<Value> SavedMask = CurrentMask;
    if (UpperBound.RuntimeMap) {
      if (Operation *Terminator = terminatorOrNull(*NewFor.getBody()))
        Builder.setInsertionPoint(Terminator);
      else
        Builder.setInsertionPointToEnd(NewFor.getBody());
      std::optional<Value> LoopMask;
      for (AffineExpr Expr : UpperBound.RuntimeMap.getResults()) {
        Value RuntimeUpper =
            emitAffineExpr(For.getLoc(), Expr, UpperBound.RuntimeOperands,
                           UpperBound.RuntimeMap.getNumDims(), *For);
        Value IV = NewFor.getInductionVar();
        coerceBinaryOperands(For.getLoc(), IV, RuntimeUpper, *For);
        Value BoundMask = Builder.create<arith::CmpIOp>(
            For.getLoc(), arith::CmpIPredicate::slt, IV, RuntimeUpper);
        LoopMask = combinePredicates(For.getLoc(), LoopMask, BoundMask);
      }
      CurrentMask = combinePredicates(For.getLoc(), SavedMask, *LoopMask);
    }

    if (failed(lowerLoopBody(For.getRegion(), NewFor.getBody(),
                             NewFor.getResults(),
                             affine::AffineYieldOp::getOperationName(),
                             affine::AffineYieldOp::getOperationName())))
      return failure();
    CurrentMask = SavedMask;

    restoreBindings(SavedBindings);
    for (auto It : llvm::zip_equal(For.getResults(), NewFor.getResults()))
      bindValue(std::get<0>(It), std::get<1>(It));

    EraseRoots.push_back(For.getOperation());
    EraseRootSet.insert(For.getOperation());
    Builder.setInsertionPointAfter(NewFor);
    return success();
  }

  bool affineBoundHasThreadDependentOperand(ValueRange Operands,
                                            Operation &ErrorOp) {
    for (Value Operand : Operands)
      if (isa<ShapedType>(materializeOperand(Operand, ErrorOp).getType()))
        return true;
    return false;
  }

  LogicalResult executeNormalizedAffineFor(affine::AffineForOp For) {
    if (For.getLowerBoundMap().getNumResults() != 1 ||
        For.getUpperBoundMap().getNumResults() != 1)
      return For.emitError(
          "tilelift lower only supports single-result normalized affine.for");
    if (For.getStep() <= 0)
      return For.emitError("tilelift lower requires positive affine.for step");

    Value Lower = emitAffineExpr(For.getLoc(), For.getLowerBoundMap().getResult(0),
                                 For.getLowerBoundOperands(),
                                 For.getLowerBoundMap().getNumDims(), *For);
    Value Upper = emitAffineExpr(For.getLoc(), For.getUpperBoundMap().getResult(0),
                                 For.getUpperBoundOperands(),
                                 For.getUpperBoundMap().getNumDims(), *For);
    if (isa<ShapedType>(Upper.getType()))
      return For.emitError("tilelift lower requires uniform affine.for upper "
                           "bound for normalized loop");
    if (!isUniformValue(Upper))
      return For.emitError("tilelift lower requires lane-independent affine.for "
                           "upper bound");

    Value Step =
        Builder.create<arith::ConstantIndexOp>(For.getLoc(), For.getStep());
    Value Max = buildDynamicNormalizedTripCount(For.getLoc(), Lower, Upper, Step,
                                                *For);
    if (!Max)
      return For.emitError("tilelift lower requires scalar loop bounds");

    SmallVector<Value, 4> Inits = lowerLoopInits(For.getInits(), *For);

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == For->getBlock())
      Builder.setInsertionPoint(For);

    Value Zero = Builder.create<arith::ConstantIndexOp>(For.getLoc(), 0);
    Value One = Builder.create<arith::ConstantIndexOp>(For.getLoc(), 1);
    auto NewFor = Builder.create<scf::ForOp>(For.getLoc(), Zero, Max, One, Inits);

    Operation *Terminator = terminatorOrNull(*NewFor.getBody());
    if (Terminator)
      Builder.setInsertionPoint(Terminator);
    else
      Builder.setInsertionPointToEnd(NewFor.getBody());
    Value Iter = NewFor.getInductionVar();
    Value ScaledIter = Iter;
    coerceBinaryOperands(For.getLoc(), ScaledIter, Step, *For);
    ScaledIter =
        Builder.create<arith::MulIOp>(For.getLoc(), ScaledIter, Step).getResult();
    coerceBinaryOperands(For.getLoc(), Lower, ScaledIter, *For);
    Value RuntimeIV =
        Builder.create<arith::AddIOp>(For.getLoc(), Lower, ScaledIter).getResult();
    Value RuntimeUpper = Upper;
    coerceBinaryOperands(For.getLoc(), RuntimeIV, RuntimeUpper, *For);
    Value Active = Builder.create<arith::CmpIOp>(
        For.getLoc(), arith::CmpIPredicate::slt, RuntimeIV, RuntimeUpper);

    SmallVector<std::pair<Value, std::optional<Value>>, 4> SavedBindings;
    saveBinding(For.getInductionVar(), SavedBindings);
    bindValue(For.getInductionVar(), RuntimeIV);
    for (auto It :
         llvm::zip_equal(For.getRegionIterArgs(), NewFor.getRegionIterArgs())) {
      saveBinding(std::get<0>(It), SavedBindings);
      bindValue(std::get<0>(It), std::get<1>(It));
    }

    std::optional<Value> SavedMask = CurrentMask;
    CurrentMask = combinePredicates(For.getLoc(), SavedMask, Active);
    if (failed(lowerLoopBody(For.getRegion(), NewFor.getBody(),
                             NewFor.getResults(),
                             affine::AffineYieldOp::getOperationName(),
                             scf::YieldOp::getOperationName())))
      return failure();
    CurrentMask = SavedMask;

    restoreBindings(SavedBindings);
    for (auto It : llvm::zip_equal(For.getResults(), NewFor.getResults()))
      bindValue(std::get<0>(It), std::get<1>(It));

    EraseRoots.push_back(For.getOperation());
    EraseRootSet.insert(For.getOperation());
    Builder.setInsertionPointAfter(NewFor);
    return success();
  }

  LogicalResult executeScfFor(scf::ForOp For) {
    Value Lower = materializeOperand(For.getLowerBound(), *For);
    Value Upper = materializeOperand(For.getUpperBound(), *For);
    Value Step = materializeLoopBound(For.getStep(), *For);
    SmallVector<Value, 4> Inits = lowerLoopInits(For.getInitArgs(), *For);

    bool HasThreadDependentBound =
        isa<ShapedType>(Lower.getType()) || isa<ShapedType>(Upper.getType());
    if (HasThreadDependentBound)
      return executeNormalizedScfFor(For, Lower, Upper, Step, Inits);

    if (!Lower.getType().isIndex() && !isa<IntegerType>(Lower.getType()))
      fail(*For, "tilelift lower requires integer loop bounds");
    if (!Upper.getType().isIndex() && !isa<IntegerType>(Upper.getType()))
      fail(*For, "tilelift lower requires integer loop bounds");

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == For->getBlock())
      Builder.setInsertionPoint(For);

    auto NewFor =
        Builder.create<scf::ForOp>(For.getLoc(), Lower, Upper, Step, Inits);

    SmallVector<std::pair<Value, std::optional<Value>>, 4> SavedBindings;
    saveBinding(For.getInductionVar(), SavedBindings);
    bindValue(For.getInductionVar(), NewFor.getInductionVar());
    for (auto It :
         llvm::zip_equal(For.getRegionIterArgs(), NewFor.getRegionIterArgs())) {
      saveBinding(std::get<0>(It), SavedBindings);
      bindValue(std::get<0>(It), std::get<1>(It));
    }

    if (failed(lowerLoopBody(For.getRegion(), NewFor.getBody(),
                             NewFor.getResults(),
                             scf::YieldOp::getOperationName(),
                             scf::YieldOp::getOperationName())))
      return failure();

    restoreBindings(SavedBindings);
    for (auto It : llvm::zip_equal(For.getResults(), NewFor.getResults()))
      bindValue(std::get<0>(It), std::get<1>(It));

    EraseRoots.push_back(For.getOperation());
    EraseRootSet.insert(For.getOperation());
    Builder.setInsertionPointAfter(NewFor);
    return success();
  }

  LogicalResult executeNormalizedScfFor(scf::ForOp For, Value Lower,
                                        Value Upper, Value Step,
                                        SmallVector<Value, 4> Inits) {
    std::optional<int64_t> MaxTrip =
        matchSmallWindowTripCount(For.getLowerBound(), For.getUpperBound(),
                                  For.getStep());
    if (!MaxTrip) {
      auto LookupValueBounds = [&](Value V) { return integerBoundsForValue(V); };
      FailureOr<int64_t> AnalyzedTrip =
          analyzeMaxTripCount(For.getLowerBound(), For.getUpperBound(),
                              For.getStep(), LookupValueBounds);
      if (succeeded(AnalyzedTrip))
        MaxTrip = *AnalyzedTrip;
    }

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == For->getBlock())
      Builder.setInsertionPoint(For);

    Value Max;
    if (MaxTrip) {
      Max = Builder.create<arith::ConstantIndexOp>(For.getLoc(), *MaxTrip);
    } else {
      Max = buildDynamicNormalizedTripCount(For.getLoc(), Lower, Upper, Step,
                                            *For);
      if (!Max)
        return For.emitError("tilelift lower requires scalar loop bounds");
    }

    Value Zero = Builder.create<arith::ConstantIndexOp>(For.getLoc(), 0);
    Value One = Builder.create<arith::ConstantIndexOp>(For.getLoc(), 1);
    auto NewFor = Builder.create<scf::ForOp>(For.getLoc(), Zero, Max, One, Inits);

    Operation *Terminator = terminatorOrNull(*NewFor.getBody());
    if (Terminator)
      Builder.setInsertionPoint(Terminator);
    else
      Builder.setInsertionPointToEnd(NewFor.getBody());
    Value Iter = NewFor.getInductionVar();
    Value ScaledIter = Iter;
    coerceBinaryOperands(For.getLoc(), ScaledIter, Step, *For);
    ScaledIter =
        Builder.create<arith::MulIOp>(For.getLoc(), ScaledIter, Step).getResult();
    coerceBinaryOperands(For.getLoc(), Lower, ScaledIter, *For);
    Value RuntimeIV =
        Builder.create<arith::AddIOp>(For.getLoc(), Lower, ScaledIter).getResult();
    Value RuntimeUpper = Upper;
    coerceBinaryOperands(For.getLoc(), RuntimeIV, RuntimeUpper, *For);
    Value Active = Builder.create<arith::CmpIOp>(
        For.getLoc(), arith::CmpIPredicate::slt, RuntimeIV, RuntimeUpper);

    SmallVector<std::pair<Value, std::optional<Value>>, 4> SavedBindings;
    saveBinding(For.getInductionVar(), SavedBindings);
    bindValue(For.getInductionVar(), RuntimeIV);
    for (auto It :
         llvm::zip_equal(For.getRegionIterArgs(), NewFor.getRegionIterArgs())) {
      saveBinding(std::get<0>(It), SavedBindings);
      bindValue(std::get<0>(It), std::get<1>(It));
    }

    std::optional<Value> SavedMask = CurrentMask;
    CurrentMask = combinePredicates(For.getLoc(), SavedMask, Active);
    if (failed(lowerLoopBody(For.getRegion(), NewFor.getBody(),
                             NewFor.getResults(),
                             scf::YieldOp::getOperationName(),
                             scf::YieldOp::getOperationName())))
      return failure();
    CurrentMask = SavedMask;

    restoreBindings(SavedBindings);
    for (auto It : llvm::zip_equal(For.getResults(), NewFor.getResults()))
      bindValue(std::get<0>(It), std::get<1>(It));

    EraseRoots.push_back(For.getOperation());
    EraseRootSet.insert(For.getOperation());
    Builder.setInsertionPointAfter(NewFor);
    return success();
  }

  Value integerConstantLike(Location Loc, Type Ty, int64_t Value,
                            Operation &ErrorOp) {
    if (Ty.isIndex())
      return Builder.create<arith::ConstantIndexOp>(Loc, Value);
    if (auto IntTy = dyn_cast<IntegerType>(Ty))
      return Builder.create<arith::ConstantIntOp>(Loc, Value, IntTy.getWidth());
    fail(ErrorOp, "tilelift lower requires integer loop bounds");
  }

  std::optional<int64_t> constantLowerBound(Value V) const {
    if (std::optional<IntegerValueBounds> Bounds = integerBoundsForValue(V))
      if (Bounds->Lower)
        return *Bounds->Lower;

    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return constantLowerBound(Splat.getSrc());

    if (std::optional<int64_t> Constant = constantIntValue(V))
      return *Constant;

    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
      return constantLowerBound(Cast.getIn());
    if (auto Cast = V.getDefiningOp<arith::IndexCastUIOp>())
      return constantLowerBound(Cast.getIn());
    if (auto Ext = V.getDefiningOp<arith::ExtSIOp>())
      return constantLowerBound(Ext.getIn());
    if (auto Ext = V.getDefiningOp<arith::ExtUIOp>())
      return constantLowerBound(Ext.getIn());
    if (auto Trunc = V.getDefiningOp<arith::TruncIOp>())
      return constantLowerBound(Trunc.getIn());

    if (auto Add = V.getDefiningOp<arith::AddIOp>()) {
      std::optional<int64_t> Lhs = constantLowerBound(Add.getLhs());
      std::optional<int64_t> Rhs = constantLowerBound(Add.getRhs());
      if (Lhs && Rhs)
        return *Lhs + *Rhs;
    }

    if (auto Sub = V.getDefiningOp<arith::SubIOp>()) {
      std::optional<int64_t> Lhs = constantLowerBound(Sub.getLhs());
      std::optional<int64_t> RhsMax = constantUpperBound(Sub.getRhs());
      if (Lhs && RhsMax)
        return *Lhs - *RhsMax;
    }

    if (auto Mul = V.getDefiningOp<arith::MulIOp>()) {
      Value Factor = Mul.getLhs();
      std::optional<int64_t> Constant = constantIntValue(Mul.getRhs());
      if (!Constant) {
        Factor = Mul.getRhs();
        Constant = constantIntValue(Mul.getLhs());
      }
      if (Constant && *Constant >= 0) {
        std::optional<int64_t> FactorLower = constantLowerBound(Factor);
        if (FactorLower)
          return *FactorLower * *Constant;
      }
    }

    if (auto Rem = V.getDefiningOp<arith::RemSIOp>()) {
      std::optional<int64_t> Divisor = constantIntValue(Rem.getRhs());
      std::optional<int64_t> DividendLower = constantLowerBound(Rem.getLhs());
      if (Divisor && *Divisor > 0 && DividendLower && *DividendLower >= 0)
        return 0;
    }

    if (auto Rem = V.getDefiningOp<arith::RemUIOp>()) {
      std::optional<int64_t> Divisor = constantIntValue(Rem.getRhs());
      if (Divisor && *Divisor > 0)
        return 0;
    }

    if (auto Div = V.getDefiningOp<arith::DivSIOp>()) {
      std::optional<int64_t> Divisor = constantIntValue(Div.getRhs());
      std::optional<int64_t> DividendLower = constantLowerBound(Div.getLhs());
      if (Divisor && *Divisor > 0 && DividendLower && *DividendLower >= 0)
        return *DividendLower / *Divisor;
    }

    if (auto Select = V.getDefiningOp<arith::SelectOp>()) {
      std::optional<int64_t> TrueLower =
          constantLowerBound(Select.getTrueValue());
      std::optional<int64_t> FalseLower =
          constantLowerBound(Select.getFalseValue());
      if (TrueLower && FalseLower)
        return std::min(*TrueLower, *FalseLower);
    }

    return std::nullopt;
  }

  std::optional<int64_t> constantUpperBound(Value V) const {
    if (std::optional<IntegerValueBounds> Bounds = integerBoundsForValue(V))
      if (Bounds->Upper)
        return *Bounds->Upper;

    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return constantUpperBound(Splat.getSrc());

    if (std::optional<int64_t> Constant = constantIntValue(V))
      return *Constant;

    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
      return constantUpperBound(Cast.getIn());
    if (auto Cast = V.getDefiningOp<arith::IndexCastUIOp>())
      return constantUpperBound(Cast.getIn());
    if (auto Ext = V.getDefiningOp<arith::ExtSIOp>())
      return constantUpperBound(Ext.getIn());
    if (auto Ext = V.getDefiningOp<arith::ExtUIOp>())
      return constantUpperBound(Ext.getIn());
    if (auto Trunc = V.getDefiningOp<arith::TruncIOp>())
      return constantUpperBound(Trunc.getIn());

    if (auto Add = V.getDefiningOp<arith::AddIOp>()) {
      std::optional<int64_t> Lhs = constantUpperBound(Add.getLhs());
      std::optional<int64_t> Rhs = constantUpperBound(Add.getRhs());
      if (Lhs && Rhs)
        return *Lhs + *Rhs;
    }

    if (auto Sub = V.getDefiningOp<arith::SubIOp>()) {
      std::optional<int64_t> Lhs = constantUpperBound(Sub.getLhs());
      std::optional<int64_t> RhsLower = constantLowerBound(Sub.getRhs());
      if (Lhs && RhsLower)
        return *Lhs - *RhsLower;
    }

    if (auto Mul = V.getDefiningOp<arith::MulIOp>()) {
      Value Factor = Mul.getLhs();
      std::optional<int64_t> Constant = constantIntValue(Mul.getRhs());
      if (!Constant) {
        Factor = Mul.getRhs();
        Constant = constantIntValue(Mul.getLhs());
      }
      if (Constant && *Constant >= 0) {
        std::optional<int64_t> FactorUpper = constantUpperBound(Factor);
        if (FactorUpper)
          return *FactorUpper * *Constant;
      }
    }

    if (auto Rem = V.getDefiningOp<arith::RemSIOp>()) {
      std::optional<int64_t> Divisor = constantIntValue(Rem.getRhs());
      std::optional<int64_t> DividendLower = constantLowerBound(Rem.getLhs());
      if (Divisor && *Divisor > 0 && DividendLower && *DividendLower >= 0)
        return *Divisor - 1;
    }

    if (auto Rem = V.getDefiningOp<arith::RemUIOp>()) {
      std::optional<int64_t> Divisor = constantIntValue(Rem.getRhs());
      if (Divisor && *Divisor > 0)
        return *Divisor - 1;
    }

    if (auto Div = V.getDefiningOp<arith::DivSIOp>()) {
      std::optional<int64_t> Divisor = constantIntValue(Div.getRhs());
      std::optional<int64_t> DividendUpper = constantUpperBound(Div.getLhs());
      if (Divisor && *Divisor > 0 && DividendUpper && *DividendUpper >= 0)
        return *DividendUpper / *Divisor;
    }

    if (auto Select = V.getDefiningOp<arith::SelectOp>()) {
      std::optional<int64_t> TrueUpper =
          constantUpperBound(Select.getTrueValue());
      std::optional<int64_t> FalseUpper =
          constantUpperBound(Select.getFalseValue());
      if (TrueUpper && FalseUpper)
        return std::max(*TrueUpper, *FalseUpper);
    }

    return std::nullopt;
  }

  Value buildDynamicNormalizedTripCount(Location Loc, Value Lower, Value Upper,
                                        Value Step, Operation &ErrorOp) {
    if (isa<ShapedType>(Upper.getType()))
      return Value();
    if (!isUniformValue(Upper) || !isUniformValue(Step))
      return Value();

    std::optional<int64_t> StepValue = constantIntValue(Step);
    if (!StepValue || *StepValue <= 0)
      return Value();

    std::optional<int64_t> LowerMin = constantLowerBound(Lower);
    if (!LowerMin)
      return Value();

    Value LowerMinValue =
        integerConstantLike(Loc, Upper.getType(), *LowerMin, ErrorOp);
    Value Span = Builder.create<arith::SubIOp>(Loc, Upper, LowerMinValue);
    Value Zero = integerConstantLike(Loc, Upper.getType(), 0, ErrorOp);
    Value IsNegative = Builder.create<arith::CmpIOp>(
        Loc, arith::CmpIPredicate::slt, Span, Zero);
    Value PositiveSpan =
        Builder.create<arith::SelectOp>(Loc, IsNegative, Zero, Span);
    Value StepMinusOne =
        integerConstantLike(Loc, Upper.getType(), *StepValue - 1, ErrorOp);
    Value Numerator =
        Builder.create<arith::AddIOp>(Loc, PositiveSpan, StepMinusOne);
    Value StepValueOp =
        integerConstantLike(Loc, Upper.getType(), *StepValue, ErrorOp);
    return Builder.create<arith::DivSIOp>(Loc, Numerator, StepValueOp)
        .getResult();
  }

  LogicalResult lowerLoopBody(Region &OldRegion, Block *NewBody,
                              ResultRange NewResults,
                              StringRef OldYieldOpName,
                              StringRef NewYieldOpName) {
    Operation *DefaultTerminator = terminatorOrNull(*NewBody);
    if (DefaultTerminator)
      Builder.setInsertionPoint(DefaultTerminator);
    else
      Builder.setInsertionPointToEnd(NewBody);

    if (failed(executeRegion(OldRegion)))
      return failure();

    Operation *OldTerminator = terminatorOrNull(OldRegion.front());
    if (!OldTerminator ||
        OldTerminator->getName().getStringRef() != OldYieldOpName)
      return OldRegion.getParentOp()->emitError(
          "tilelift lower expected loop yield terminator");
    if (OldTerminator->getNumOperands() != NewResults.size())
      return OldTerminator->emitError(
          "tilelift lower loop yield arity mismatch");

    if (Operation *Terminator = terminatorOrNull(*NewBody))
      Terminator->erase();
    Builder.setInsertionPointToEnd(NewBody);

    SmallVector<Value, 4> YieldValues;
    for (auto It : llvm::enumerate(
             llvm::zip_equal(OldTerminator->getOperands(), NewResults))) {
      Value YieldValue =
          materializeOperand(std::get<0>(It.value()), *OldTerminator);
      YieldValue = coerceValueToType(
          OldTerminator->getLoc(), YieldValue, std::get<1>(It.value()).getType(),
          *OldTerminator);
      if (CurrentMask && NewBody->getNumArguments() > It.index() + 1) {
        Value Previous = NewBody->getArgument(It.index() + 1);
        Value Mask = *CurrentMask;
        coerceBinaryOperands(OldTerminator->getLoc(), YieldValue, Previous,
                             *OldTerminator);
        coerceBinaryOperands(OldTerminator->getLoc(), Mask, YieldValue,
                             *OldTerminator);
        YieldValue = Builder.create<arith::SelectOp>(
            OldTerminator->getLoc(), Mask, YieldValue, Previous);
      }
      YieldValues.push_back(YieldValue);
    }

    if (NewYieldOpName == affine::AffineYieldOp::getOperationName()) {
      Builder.create<affine::AffineYieldOp>(OldTerminator->getLoc(),
                                            YieldValues);
    } else {
      Builder.create<scf::YieldOp>(OldTerminator->getLoc(), YieldValues);
    }
    return success();
  }

  bool isScalarIfCloneable(Operation &Op) {
    return succeeded(llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
                         .Case<arith::ConstantOp, arith::IndexCastOp,
                               arith::ExtSIOp, arith::ExtUIOp,
                               arith::TruncIOp, arith::AddIOp, arith::SubIOp,
                               arith::MulIOp, arith::DivSIOp, arith::RemSIOp,
                               arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                               arith::ShLIOp, arith::ShRSIOp,
                               arith::ShRUIOp, arith::CmpIOp, arith::SelectOp>(
                             [](auto) { return success(); })
                         .Default([](Operation *) { return failure(); }));
  }

  Value cloneScalarAffineIfYield(Block &Block, Operation &ErrorOp) {
    auto Yield = dyn_cast<affine::AffineYieldOp>(Block.getTerminator());
    if (!Yield || Yield.getNumOperands() != 1)
      fail(ErrorOp, "tilelift lower unsupported scalar affine.if yield");

    IRMapping Mapping;
    for (Operation &Nested : Block.without_terminator()) {
      if (!isScalarIfCloneable(Nested))
        fail(ErrorOp, "tilelift lower unsupported scalar affine.if body");
      for (Value Operand : Nested.getOperands())
        if (!Mapping.contains(Operand))
          Mapping.map(Operand, materializeOperand(Operand, ErrorOp));
      Operation *Cloned = Builder.clone(Nested, Mapping);
      for (auto It : llvm::zip_equal(Nested.getResults(), Cloned->getResults()))
        Mapping.map(std::get<0>(It), std::get<1>(It));
    }

    Value YieldValue = Yield.getOperand(0);
    if (Mapping.contains(YieldValue))
      return Mapping.lookup(YieldValue);
    return materializeOperand(YieldValue, ErrorOp);
  }

  Value emitScalarMask(Location Loc, IntegerSet Set, ValueRange Operands,
                       Operation &ErrorOp) {
    SmallVector<Value, 4> Inputs;
    for (Value Operand : Operands)
      Inputs.push_back(materializeOperand(Operand, ErrorOp));

    Value Mask;
    for (unsigned I = 0, E = Set.getNumConstraints(); I < E; ++I) {
      Value ConstraintMask = emitAffineConstraintMask(
          Loc, Set.getConstraint(I), Set.isEq(I), Inputs, Set.getNumDims(),
          ErrorOp);
      if (!ConstraintMask) {
        Value Constraint =
            emitAffineExprFallback(Loc, Set.getConstraint(I), Inputs,
                                   Set.getNumDims(), ErrorOp);
        Value Zero = Builder.create<arith::ConstantIndexOp>(Loc, 0);
        coerceBinaryOperands(Loc, Constraint, Zero, ErrorOp);

        arith::CmpIPredicate Predicate =
            Set.isEq(I) ? arith::CmpIPredicate::eq : arith::CmpIPredicate::sge;
        ConstraintMask =
            Builder.create<arith::CmpIOp>(Loc, Predicate, Constraint, Zero);
      }
      Mask = Mask ? Builder.create<arith::AndIOp>(Loc, Mask, ConstraintMask)
                  : ConstraintMask;
    }

    if (!Mask)
      Mask = Builder.create<arith::ConstantIntOp>(Loc, 1, 1);
    return Mask;
  }

  LogicalResult executeScalarAffineIf(affine::AffineIfOp If) {
    if (!If.hasElse() || If.getNumResults() != 1)
      return If.emitError("tilelift lower unsupported scalar affine.if");
    if (!If.getThenRegion().hasOneBlock() || !If.getElseRegion().hasOneBlock())
      return executeUnsupported(If);

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == If->getBlock())
      Builder.setInsertionPoint(If);

    Value Condition =
        emitScalarMask(If.getLoc(), If.getIntegerSet(), If.getOperands(), *If);
    Value ThenValue = cloneScalarAffineIfYield(If.getThenRegion().front(), *If);
    Value ElseValue = cloneScalarAffineIfYield(If.getElseRegion().front(), *If);
    coerceBinaryOperands(If.getLoc(), ThenValue, ElseValue, *If);
    Value Result =
        Builder.create<arith::SelectOp>(If.getLoc(), Condition, ThenValue,
                                        ElseValue);
    bindValue(If.getResult(0), Result);

    EraseRoots.push_back(If.getOperation());
    EraseRootSet.insert(If.getOperation());
    return success();
  }

  Operation *terminatorOrNull(Block &Block) const {
    if (Block.empty())
      return nullptr;
    Operation &Back = Block.back();
    if (Back.hasTrait<OpTrait::IsTerminator>())
      return &Back;
    return nullptr;
  }

  Value materializeLoopBound(Value Bound, Operation &ErrorOp) {
    Value Materialized = materializeOperand(Bound, ErrorOp);
    if (isa<ShapedType>(Materialized.getType()))
      fail(ErrorOp, "tilelift lower requires scalar loop bounds");
    if (!Materialized.getType().isIndex() &&
        !isa<IntegerType>(Materialized.getType()))
      fail(ErrorOp, "tilelift lower requires integer loop bounds");
    return Materialized;
  }

  Value stripIndexCast(Value V) const {
    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
      return Cast.getOperand();
    return V;
  }

  std::optional<int64_t> constantIntValue(Value V) const {
    V = stripIndexCast(V);
    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return constantIntValue(Splat.getSrc());
    auto Constant = V.getDefiningOp<arith::ConstantOp>();
    if (!Constant)
      return std::nullopt;
    auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
    if (!Attr)
      return std::nullopt;
    return Attr.getInt();
  }

  bool isUniformValue(Value V) const {
    DenseSet<Value> Visiting;
    return isUniformValue(V, Visiting);
  }

  bool isUniformMemoryBase(Value V, DenseSet<Value> &Visiting) const {
    auto Mapped = ValueMap.find(V);
    if (Mapped != ValueMap.end() && Mapped->second != V)
      return isUniformMemoryBase(Mapped->second, Visiting);

    if (!V.getDefiningOp())
      return true;
    if (!Visiting.insert(V).second)
      return true;

    bool Uniform = false;
    if (auto Cast = V.getDefiningOp<memref::CastOp>())
      Uniform = isUniformMemoryBase(Cast.getSource(), Visiting);

    Visiting.erase(V);
    return Uniform;
  }

  bool areUniformValues(ValueRange Values, DenseSet<Value> &Visiting) const {
    return llvm::all_of(Values, [&](Value Operand) {
      return isUniformValue(Operand, Visiting);
    });
  }

  bool isUniformValue(Value V, DenseSet<Value> &Visiting) const {
    auto Mapped = ValueMap.find(V);
    if (Mapped != ValueMap.end() && Mapped->second != V)
      return isUniformValue(Mapped->second, Visiting);

    if (isa<ShapedType>(V.getType())) {
      if (auto Splat = V.getDefiningOp<tile::SplatOp>())
        return isUniformValue(Splat.getSrc(), Visiting);
      return false;
    }

    for (const ThreadContext &Context : llvm::reverse(ContextStack)) {
      for (Value IV : Context.IVs)
        if (IV == V)
          return false;
      for (Value Coordinate : Context.Coordinates)
        if (Coordinate == V)
          return false;
    }

    Operation *Def = V.getDefiningOp();
    if (!Def)
      return true;
    if (!Visiting.insert(V).second)
      return true;

    if (auto Load = dyn_cast<memref::LoadOp>(Def)) {
      bool Uniform = isUniformMemoryBase(Load.getMemRef(), Visiting) &&
                     areUniformValues(Load.getIndices(), Visiting);
      Visiting.erase(V);
      return Uniform;
    }
    if (auto Load = dyn_cast<affine::AffineLoadOp>(Def)) {
      bool Uniform = isUniformMemoryBase(Load.getMemref(), Visiting) &&
                     areUniformValues(Load.getMapOperands(), Visiting);
      Visiting.erase(V);
      return Uniform;
    }

    bool Uniform = succeeded(llvm::TypeSwitch<Operation *, LogicalResult>(Def)
        .Case<arith::ConstantOp, tile::GetProgramIdOp, tile::GetNumProgramsOp>(
            [](auto) { return success(); })
        .Case<affine::AffineApplyOp>([&](auto) {
          return areUniformValues(Def->getOperands(), Visiting) ? success()
                                                                : failure();
        })
        .Case<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
              arith::ExtUIOp, arith::TruncIOp, arith::AddIOp, arith::SubIOp,
              arith::MulIOp, arith::DivSIOp, arith::DivUIOp, arith::RemSIOp,
              arith::RemUIOp, arith::FloorDivSIOp, arith::CeilDivSIOp,
              arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp,
              arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
              arith::ShRSIOp, arith::ShRUIOp, arith::CmpIOp, arith::SelectOp>(
            [&](auto) {
          return areUniformValues(Def->getOperands(), Visiting) ? success()
                                                                : failure();
        })
        .Default([](Operation *) { return failure(); }));
    Visiting.erase(V);
    return Uniform;
  }

  std::optional<int64_t> divisorFromDivPlusOne(Value V) const {
    V = stripIndexCast(V);
    auto Add = V.getDefiningOp<arith::AddIOp>();
    if (!Add)
      return std::nullopt;
    Value DivValue = Add.getLhs();
    if (constantIntValue(Add.getLhs()) == 1)
      DivValue = Add.getRhs();
    else if (constantIntValue(Add.getRhs()) != 1)
      return std::nullopt;

    auto Div = DivValue.getDefiningOp<arith::DivSIOp>();
    if (!Div)
      return std::nullopt;
    std::optional<int64_t> Divisor = constantIntValue(Div.getRhs());
    if (!Divisor || *Divisor <= 0)
      return std::nullopt;
    return Divisor;
  }

  std::optional<int64_t> windowSizeFromStart(Value V) const {
    V = stripIndexCast(V);
    auto If = V.getDefiningOp<scf::IfOp>();
    if (!If || If.getNumResults() != 1)
      return std::nullopt;
    auto Cmp = If.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp || Cmp.getPredicate() != arith::CmpIPredicate::slt)
      return std::nullopt;
    return constantIntValue(Cmp.getRhs());
  }

  std::optional<int64_t> matchSmallWindowTripCount(Value Lower, Value Upper,
                                                   Value Step) const {
    if (constantIntValue(Step) != 1)
      return std::nullopt;
    std::optional<int64_t> Window = windowSizeFromStart(Lower);
    if (!Window)
      return std::nullopt;

    Upper = stripIndexCast(Upper);
    auto MinCall = Upper.getDefiningOp<func::CallOp>();
    if (!MinCall || MinCall.getCallee() != "__nv_min" ||
        MinCall.getNumOperands() != 2)
      return std::nullopt;
    std::optional<int64_t> Stride = divisorFromDivPlusOne(MinCall.getOperand(0));
    if (!Stride)
      return std::nullopt;
    return llvm::divideCeil(*Window, *Stride);
  }

  LoweredAffineBound lowerAffineLoopBound(AffineMap Map, ValueRange Operands,
                                          Operation &ErrorOp,
                                          bool AllowRuntimeMask) {
    SmallVector<Value, 4> Materialized;
    bool HasThreadDependentOperand = false;
    for (Value Operand : Operands) {
      Value Lowered = materializeOperand(Operand, ErrorOp);
      if (isa<ShapedType>(Lowered.getType())) {
        HasThreadDependentOperand = true;
      } else if (!Lowered.getType().isIndex() &&
                 !isa<IntegerType>(Lowered.getType())) {
        fail(ErrorOp, "tilelift lower requires integer loop bounds");
      }
      Materialized.push_back(Lowered);
    }

    if (!HasThreadDependentOperand)
      return {Map, std::move(Materialized)};

    auto LookupValueBounds = [&](Value V) { return integerBoundsForValue(V); };
    FailureOr<AffineBoundResult> Bound =
        analyzeAffineBound(Map, Operands, LookupValueBounds);
    if (failed(Bound))
      fail(ErrorOp, "tilelift lower requires scalar loop bounds");
    if (Bound->RequiresRuntimeMask && !AllowRuntimeMask)
      fail(ErrorOp, "tilelift lower requires scalar loop bounds");

    SmallVector<Value, 4> BoundOperands;
    BoundOperands.reserve(Bound->Operands.size());
    for (Value Operand : Bound->Operands) {
      Value Materialized = materializeOperand(Operand, ErrorOp);
      if (isa<ShapedType>(Materialized.getType()))
        fail(ErrorOp,
             "tilelift lower symbolic loop bound still depends on thread");
      BoundOperands.push_back(Materialized);
    }
    LoweredAffineBound Result{Bound->Map, std::move(BoundOperands)};
    if (Bound->RequiresRuntimeMask) {
      if (Map.getNumResults() != 1)
        fail(ErrorOp, "tilelift lower only supports one masked loop bound");
      Result.RuntimeMap = Map;
      Result.RuntimeOperands.assign(Operands.begin(), Operands.end());
    }
    return Result;
  }

  std::optional<IntegerValueBounds> integerBoundsForValue(Value V) const {
    for (const ThreadContext &Context : llvm::reverse(ContextStack)) {
      for (auto It : llvm::enumerate(Context.IVs)) {
        if (It.value() == V)
          return IntegerValueBounds{Context.Bounds[It.index()].first,
                                    Context.Bounds[It.index()].second - 1};
        if (Context.Coordinates[It.index()] == V)
          return IntegerValueBounds{Context.Bounds[It.index()].first,
                                    Context.Bounds[It.index()].second - 1};
        auto Mapped = ValueMap.find(V);
        if (Mapped != ValueMap.end() &&
            Mapped->second == Context.Coordinates[It.index()])
          return IntegerValueBounds{Context.Bounds[It.index()].first,
                                    Context.Bounds[It.index()].second - 1};
      }
    }
    if (V.getDefiningOp<tile::GetProgramIdOp>())
      return IntegerValueBounds{/*Lower=*/0, /*Upper=*/std::nullopt};
    return std::nullopt;
  }

  SmallVector<Value, 4> lowerLoopInits(ValueRange Inits, Operation &ErrorOp) {
    SmallVector<Value, 4> Result;
    Result.reserve(Inits.size());
    for (Value Init : Inits) {
      Value Materialized = materializeOperand(Init, ErrorOp);
      if (!ContextStack.empty() && isTileScalarType(Materialized.getType()) &&
          !isa<tile::PointerType>(Materialized.getType())) {
        Materialized = coerceToShape(ErrorOp.getLoc(), Materialized,
                                     currentThreadShape(), ErrorOp);
      }
      Result.push_back(Materialized);
    }
    return Result;
  }

  void saveBinding(Value Old,
                   SmallVectorImpl<std::pair<Value, std::optional<Value>>> &
                       SavedBindings) {
    auto It = ValueMap.find(Old);
    SavedBindings.push_back(
        {Old, It == ValueMap.end() ? std::optional<Value>() : It->second});
  }

  void restoreBindings(
      ArrayRef<std::pair<Value, std::optional<Value>>> SavedBindings) {
    for (const auto &It : llvm::reverse(SavedBindings)) {
      if (It.second)
        ValueMap[It.first] = *It.second;
      else
        ValueMap.erase(It.first);
    }
  }

  LogicalResult executeUnsupported(Operation *Op) {
    Op->emitError("tilelift lower has a dispatch case for this op, but the "
                  "handler is not implemented yet");
    return failure();
  }

  LogicalResult executeLeaf(Operation &Op) {
    return llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
        .Case<arith::ConstantOp>([&](auto Constant) {
          if (ContextStack.empty() && ForceCloneScalarOps)
            return executePointwise(*Constant);
          if (ContextStack.empty() || !isTileScalarType(Constant.getType()))
            return success();
          SmallVector<int64_t, 4> Shape = currentThreadShape();
          Type ResultTy = RankedTensorType::get(Shape, Constant.getType());
          Value Splat = Builder.create<tile::SplatOp>(Constant.getLoc(), ResultTy,
                                                      Constant.getResult());
          bindValue(Constant.getResult(), Splat);
          return success();
        })
        .Case<tile::MakePtrOp>(
            [&](auto MakePtr) { return bindResultsToSelf(*MakePtr); })
        .Case<tile::GetProgramIdOp>(
            [&](auto ProgramId) { return bindResultsToSelf(*ProgramId); })
        .Case<memref::LoadOp>(
            [&](auto Load) { return executeMemRefLoad(Load); })
        .Case<memref::StoreOp>(
            [&](auto Store) { return executeMemRefStore(Store); })
        .Case<memref::AtomicRMWOp>(
            [&](auto Atomic) { return executeMemRefAtomicRMW(Atomic); })
        .Case<affine::AffineLoadOp>(
            [&](auto Load) { return executeAffineLoad(Load); })
        .Case<affine::AffineStoreOp>(
            [&](auto Store) { return executeAffineStore(Store); })
        .Case<memref::AllocaOp>(
            [&](auto Alloc) { return executeMemRefAlloca(Alloc); })
        .Case<memref::CastOp>(
            [&](auto Cast) { return executeMemRefCast(Cast); })
        .Case<LLVM::GEPOp>([&](auto GEP) { return executeLLVMGEP(GEP); })
        .Case<LLVM::ICmpOp>([&](auto ICmp) { return executeLLVMICmp(ICmp); })
        .Case<LLVM::LoadOp>(
            [&](auto Load) { return executeLLVMLoad(Load); })
        .Case<LLVM::StoreOp>(
            [&](auto Store) { return executeLLVMStore(Store); })
        .Case<func::CallOp>([&](auto Call) { return executeCall(Call); })
        .Default([&](Operation *Leaf) {
          if (Leaf->getName().getStringRef() == "polygeist.subindex")
            return executePolygeistSubindex(*Leaf);
          if (Leaf->getName().getStringRef() == "polygeist.memref2pointer")
            return executePolygeistMemref2Pointer(*Leaf);
          if (isa<tile::TileDialect>(Leaf->getDialect()))
            return executeExistingTileOp(*Leaf);
          if (ContextStack.empty()) {
            if (ForceCloneScalarOps)
              return executePointwise(*Leaf);
            if (llvm::any_of(Leaf->getOperands(), [&](Value Operand) {
                  return ValueMap.contains(Operand);
                }))
              return executePointwise(*Leaf);
            return success();
          }
          return executePointwise(*Leaf);
        });
  }

  LogicalResult executeExistingTileOp(Operation &Op) {
    if (isa<tile::WarpReduceOp, tile::BlockReduceOp>(Op))
      return executeSpmdReduce(Op);

    IRMapping Mapping;
    bool NeedsClone = false;
    for (Value Operand : Op.getOperands()) {
      Value Materialized = materializeOperand(Operand, Op);
      if (Materialized == Operand)
        continue;
      Mapping.map(Operand, Materialized);
      NeedsClone = true;
    }

    if (!NeedsClone)
      return bindResultsToSelf(Op);

    Operation *Cloned = Builder.clone(Op, Mapping);
    for (auto It : llvm::zip_equal(Op.getResults(), Cloned->getResults()))
      bindValue(std::get<0>(It), std::get<1>(It));
    EraseRoots.push_back(&Op);
    EraseRootSet.insert(&Op);
    return success();
  }

  LogicalResult executeSpmdReduce(Operation &Op) {
    SmallVector<Value, 4> Srcs;
    SmallVector<RankedTensorType, 4> SrcTypes;
    std::optional<SmallVector<int64_t, 4>> DomainShape;

    if (ContextStack.empty())
      return Op.emitError("tilelift lower requires SPMD reduce in a thread "
                          "context");

    for (Value Operand : Op.getOperands()) {
      Value Src = materializeOperand(Operand, Op);
      auto SrcTy = dyn_cast<RankedTensorType>(Src.getType());
      if (!SrcTy)
        return Op.emitError("tilelift lower expected lifted tensor input for "
                            "SPMD reduce");
      if (SrcTy.getRank() == 0)
        return Op.emitError("tilelift lower cannot reduce rank-0 tensor");
      if (!DomainShape) {
        DomainShape =
            SmallVector<int64_t, 4>(SrcTy.getShape().begin(),
                                    SrcTy.getShape().end());
      } else if (!llvm::equal(*DomainShape, SrcTy.getShape())) {
        return Op.emitError(
            "tilelift lower requires matching SPMD reduce source shapes");
      }

      Srcs.push_back(Src);
      SrcTypes.push_back(SrcTy);
    }

    FailureOr<SmallVector<unsigned, 4>> Axes =
        spmdReduceAxes(Op, SrcTypes.front().getRank());
    if (failed(Axes))
      return failure();

    SmallVector<Value, 4> Reduced = Srcs;
    for (unsigned Axis : llvm::reverse(*Axes)) {
      SmallVector<Type, 4> ResultTypes;
      ResultTypes.reserve(Reduced.size());
      for (Value Src : Reduced) {
        auto SrcTy = dyn_cast<RankedTensorType>(Src.getType());
        if (!SrcTy)
          return Op.emitError("tilelift lower cannot reduce scalar value twice");
        FailureOr<Type> ResultTy = reduceTypeForAxis(SrcTy, Axis, Op);
        if (failed(ResultTy))
          return failure();
        ResultTypes.push_back(*ResultTy);
      }

      OperationState State(Op.getLoc(), "tt.reduce");
      State.addOperands(Reduced);
      State.addTypes(ResultTypes);
      State.addAttribute("axis", Builder.getI32IntegerAttr(Axis));
      if (Attribute Mode = Op.getAttr("mode"))
        State.addAttribute("mode", Mode);
      State.addAttribute("tilelift.reduce.scope",
                         Builder.getStringAttr(reduceScope(Op)));
      State.addRegion(std::make_unique<Region>());
      Operation *Reduce = Builder.create(State);

      IRMapping Mapping;
      Op.getRegion(0).cloneInto(&Reduce->getRegion(0), Mapping);

      Reduced.assign(Reduce->result_begin(), Reduce->result_end());
    }

    for (auto It : llvm::zip_equal(Op.getResults(), Reduced, SrcTypes)) {
      Value Broadcast = broadcastReducedResult(
          Op.getLoc(), std::get<1>(It), std::get<2>(It), *Axes, Op);
      bindValue(std::get<0>(It), Broadcast);
    }

    EraseRoots.push_back(&Op);
    EraseRootSet.insert(&Op);
    return success();
  }

  FailureOr<SmallVector<unsigned, 4>> spmdReduceAxes(Operation &Op,
                                                     unsigned Rank) {
    SmallVector<unsigned, 4> Axes;
    if (isa<tile::WarpReduceOp>(Op)) {
      unsigned Axis = ContextStack.back().LaneAxis;
      if (Axis >= Rank)
        return Op.emitError("tilelift lower reduce axis is out of range");
      Axes.push_back(Axis);
      return Axes;
    }

    for (unsigned Axis = 0; Axis < Rank; ++Axis)
      Axes.push_back(Axis);
    return Axes;
  }

  FailureOr<Type> reduceTypeForAxis(RankedTensorType SrcTy, unsigned Axis,
                                    Operation &Op) {
    if (Axis >= static_cast<unsigned>(SrcTy.getRank()))
      return Op.emitError("tilelift lower reduce axis is out of range");

    SmallVector<int64_t, 4> Shape(SrcTy.getShape().begin(),
                                  SrcTy.getShape().end());
    Shape.erase(Shape.begin() + Axis);
    if (Shape.empty())
      return Type(SrcTy.getElementType());
    return Type(RankedTensorType::get(Shape, SrcTy.getElementType()));
  }

  Value broadcastReducedResult(Location Loc, Value Reduced,
                               RankedTensorType SourceTy,
                               ArrayRef<unsigned> ReducedAxes,
                               Operation &ErrorOp) {
    Type TargetTy = SourceTy;
    if (Reduced.getType() == TargetTy)
      return Reduced;

    if (!isa<ShapedType>(Reduced.getType()))
      return Builder.create<tile::SplatOp>(Loc, TargetTy, Reduced).getResult();

    auto TensorTy = dyn_cast<RankedTensorType>(Reduced.getType());
    if (!TensorTy)
      fail(ErrorOp, "tilelift lower expected ranked reduced tensor");

    SmallVector<int64_t, 4> Shape(TensorTy.getShape().begin(),
                                  TensorTy.getShape().end());
    if (Shape.size() + ReducedAxes.size() !=
        static_cast<size_t>(SourceTy.getRank()))
      fail(ErrorOp, "tilelift lower reduced tensor rank mismatch");

    for (unsigned Axis : ReducedAxes) {
      if (Axis > Shape.size())
        fail(ErrorOp, "tilelift lower reduced axis is out of range");
      Shape.insert(Shape.begin() + Axis, 1);
      Type ExpandedTy =
          RankedTensorType::get(Shape, TensorTy.getElementType());
      Reduced = Builder.create<tile::ExpandDimsOp>(
          Loc, ExpandedTy, Reduced, Builder.getI32IntegerAttr(Axis));
    }

    if (llvm::equal(Shape, SourceTy.getShape()))
      return Reduced;
    return Builder.create<tile::BroadcastOp>(Loc, TargetTy, Reduced)
        .getResult();
  }

  StringRef reduceScope(Operation &Op) {
    if (isa<tile::WarpReduceOp>(Op))
      return "warp";
    return "block";
  }

  std::optional<Value> combinePredicates(Location Loc,
                                         std::optional<Value> Lhs,
                                         Value Rhs) {
    if (!Lhs)
      return Rhs;
    Value LhsValue = *Lhs;
    Value RhsValue = Rhs;
    coerceBinaryOperands(Loc, LhsValue, RhsValue, *Func);
    return Builder.create<arith::AndIOp>(Loc, LhsValue, RhsValue).getResult();
  }

  LogicalResult bindResultsToSelf(Operation &Op) {
    for (Value Result : Op.getResults())
      bindValue(Result, Result);
    return success();
  }

  LogicalResult executeAffineLoad(affine::AffineLoadOp Load) {
    Value Ptr = emitTilePointer(Load.getLoc(), Load.getMemref(), Load.getMap(),
                                Load.getIndices(), Load.getType(), *Load);
    Value Mask = CurrentMask.value_or(Value());
    coerceLoadOperands(Load.getLoc(), Ptr, Mask, *Load);

    Type ResultTy = tileValueTypeForPointer(Ptr.getType(), Load.getType(), *Load);

    auto TileLoad = Builder.create<tile::LoadOp>(
        Load.getLoc(), ResultTy, Ptr, Mask, Value(),
        tile::CacheModifier::NONE, tile::EvictionPolicy::NORMAL, false);
    bindValue(Load.getResult(), TileLoad.getResult());
    EraseRoots.push_back(Load.getOperation());
    EraseRootSet.insert(Load.getOperation());
    return success();
  }

  LogicalResult executeMemRefLoad(memref::LoadOp Load) {
    if (ContextStack.empty())
      return executeScalarLocalMemRefLoad(Load);

    Value Ptr = emitTilePointer(Load.getLoc(), Load.getMemRef(),
                                Load.getIndices(), Load.getType(), *Load);
    Value Mask = CurrentMask.value_or(Value());
    coerceLoadOperands(Load.getLoc(), Ptr, Mask, *Load);

    Type ResultTy = tileValueTypeForPointer(Ptr.getType(), Load.getType(), *Load);

    auto TileLoad = Builder.create<tile::LoadOp>(
        Load.getLoc(), ResultTy, Ptr, Mask, Value(),
        tile::CacheModifier::NONE, tile::EvictionPolicy::NORMAL, false);
    bindValue(Load.getResult(), TileLoad.getResult());
    EraseRoots.push_back(Load.getOperation());
    EraseRootSet.insert(Load.getOperation());
    return success();
  }

  LogicalResult executeScalarLocalMemRefLoad(memref::LoadOp Load) {
    Value Base = materializeOperand(Load.getMemRef(), *Load);
    auto LocalBase = Base.getDefiningOp<tile::MakePtrOp>();
    if (!LocalBase || !LocalBase->hasAttr("tile.alloca"))
      return Load.emitError("tilelift lower requires scalar memref.load outside "
                            "a thread context to read local alloca");

    Value Ptr = emitTilePointer(Load.getLoc(), Load.getMemRef(),
                                Load.getIndices(), Load.getType(), *Load);
    Type ResultTy =
        tileValueTypeForPointer(Ptr.getType(), Load.getType(), *Load);
    auto TileLoad = Builder.create<tile::LoadOp>(
        Load.getLoc(), ResultTy, Ptr, Value(), Value(),
        tile::CacheModifier::NONE, tile::EvictionPolicy::NORMAL, false);
    bindValue(Load.getResult(), TileLoad.getResult());
    EraseRoots.push_back(Load.getOperation());
    EraseRootSet.insert(Load.getOperation());
    return success();
  }

  void coerceLoadOperands(Location Loc, Value &Ptr, Value &Mask,
                          Operation &ErrorOp) {
    if (Mask && canUseUniformScalarLoad(Ptr)) {
      Mask = Value();
      return;
    }

    if (!isa<RankedTensorType>(Ptr.getType()) && Mask) {
      if (auto Shape = rankedShape(Mask.getType())) {
        Type PtrTensorTy = RankedTensorType::get(*Shape, Ptr.getType());
        Ptr = Builder.create<tile::SplatOp>(Loc, PtrTensorTy, Ptr);
      }
    }

    if (Mask) {
      if (auto PtrShape = rankedShape(Ptr.getType()))
        Mask = coerceValueToType(
            Loc, Mask, RankedTensorType::get(*PtrShape, Builder.getI1Type()),
            ErrorOp);
    }
  }

  bool canUseUniformScalarLoad(Value Ptr) const {
    if (isa<RankedTensorType>(Ptr.getType()))
      return false;

    auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>();
    if (!AddPtr)
      return false;

    if (!isConstantIndexLike(AddPtr.getOffset()))
      return false;

    Value Base = AddPtr.getPtr();
    auto MakePtr = Base.getDefiningOp<tile::MakePtrOp>();
    if (!MakePtr || !MakePtr->hasAttr("tile.source_arg"))
      return false;

    return true;
  }

  bool isConstantIndexLike(Value V) const {
    V = stripIndexCast(V);
    if (V.getDefiningOp<arith::ConstantIndexOp>())
      return true;
    if (auto Constant = V.getDefiningOp<arith::ConstantOp>())
      return isa<IntegerAttr>(Constant.getValue());
    return false;
  }

  LogicalResult executeAffineStore(affine::AffineStoreOp Store) {
    if (ContextStack.empty())
      return Store.emitError("tilelift lower requires affine.store in a thread "
                             "context");

    Value Ptr = emitTilePointer(Store.getLoc(), Store.getMemref(), Store.getMap(),
                                Store.getIndices(),
                                Store.getMemRefType().getElementType(), *Store);

    Value Stored = materializeOperand(Store.getValue(), *Store);
    Value Mask = CurrentMask.value_or(Value());
    coerceStoreOperands(Store.getLoc(), Ptr, Stored, Mask,
                        Store.getMemRefType().getElementType(), *Store);

    Builder.create<tile::StoreOp>(Store.getLoc(), Ptr, Stored, Mask,
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    return success();
  }

  LogicalResult executeMemRefStore(memref::StoreOp Store) {
    if (ContextStack.empty())
      return Store.emitError("tilelift lower requires memref.store in a thread "
                             "context");

    Value Ptr = emitTilePointer(Store.getLoc(), Store.getMemRef(),
                                Store.getIndices(),
                                Store.getMemRefType().getElementType(), *Store);

    Value Stored = materializeOperand(Store.getValue(), *Store);
    Value Mask = CurrentMask.value_or(Value());
    coerceStoreOperands(Store.getLoc(), Ptr, Stored, Mask,
                        Store.getMemRefType().getElementType(), *Store);

    Builder.create<tile::StoreOp>(Store.getLoc(), Ptr, Stored, Mask,
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    return success();
  }

  void coerceStoreOperands(Location Loc, Value &Ptr, Value &Stored, Value &Mask,
                           Type ElementTy, Operation &ErrorOp) {
    if (!isa<RankedTensorType>(Ptr.getType())) {
      std::optional<ArrayRef<int64_t>> Shape = rankedShape(Stored.getType());
      if (!Shape && Mask)
        Shape = rankedShape(Mask.getType());
      if (Shape) {
        Type PtrTensorTy = RankedTensorType::get(*Shape, Ptr.getType());
        Ptr = Builder.create<tile::SplatOp>(Loc, PtrTensorTy, Ptr);
      }
    }

    Type ExpectedTy = tileValueTypeForPointer(Ptr.getType(), ElementTy, ErrorOp);
    Stored = coerceValueToType(Loc, Stored, ExpectedTy, ErrorOp);

    if (Mask) {
      if (auto PtrShape = rankedShape(Ptr.getType()))
        Mask = coerceValueToType(
            Loc, Mask, RankedTensorType::get(*PtrShape, Builder.getI1Type()),
            ErrorOp);
    }
  }

  std::optional<tile::RMWOp> convertAtomicKind(arith::AtomicRMWKind Kind) {
    switch (Kind) {
    case arith::AtomicRMWKind::addi:
      return tile::RMWOp::ADD;
    case arith::AtomicRMWKind::addf:
      return tile::RMWOp::FADD;
    default:
      return std::nullopt;
    }
  }

  LogicalResult executeMemRefAtomicRMW(memref::AtomicRMWOp Atomic) {
    if (ContextStack.empty())
      return Atomic.emitError("tilelift lower requires memref.atomic_rmw in a "
                              "thread context");

    std::optional<tile::RMWOp> Kind = convertAtomicKind(Atomic.getKind());
    if (!Kind)
      return Atomic.emitError("tilelift lower only supports add atomic_rmw");

    Value Ptr = emitTilePointer(Atomic.getLoc(), Atomic.getMemref(),
                                Atomic.getIndices(),
                                Atomic.getValue().getType(), *Atomic);
    Value Stored = materializeOperand(Atomic.getValue(), *Atomic);
    Value Mask = CurrentMask.value_or(Value());
    coerceStoreOperands(Atomic.getLoc(), Ptr, Stored, Mask,
                        Atomic.getValue().getType(), *Atomic);

    auto TileAtomic = Builder.create<tile::AtomicRMWOp>(
        Atomic.getLoc(), Stored.getType(), *Kind, Ptr, Stored, Mask,
        tile::MemSemantic::RELAXED, tile::MemSyncScope::GPU);
    bindValue(Atomic.getResult(), TileAtomic.getResult());
    return success();
  }

  LogicalResult executeMemRefAlloca(memref::AllocaOp Alloca) {
    auto MemRefTy = cast<MemRefType>(Alloca.getMemref().getType());
    Type ElementTy = MemRefTy.getElementType();
    if (isa<ShapedType, tile::PointerType>(ElementTy))
      return Alloca.emitError("tilelift lower only supports local alloca with "
                              "scalar element type, got ")
             << ElementTy;
    Type PtrTy =
        tile::PointerType::get(Func.getContext(), ElementTy);
    auto Ptr = Builder.create<tile::MakePtrOp>(Alloca.getLoc(), PtrTy);
    markLocalAllocaPointer(Ptr, MemRefTy);
    bindValue(Alloca.getMemref(), Ptr.getResult());
    EraseRoots.push_back(Alloca.getOperation());
    EraseRootSet.insert(Alloca.getOperation());
    return success();
  }

  LogicalResult executeMemRefCast(memref::CastOp Cast) {
    Value Source = materializeOperand(Cast.getSource(), *Cast);
    bindValue(Cast.getResult(), Source);
    EraseRoots.push_back(Cast.getOperation());
    EraseRootSet.insert(Cast.getOperation());
    return success();
  }

  LogicalResult executePolygeistMemref2Pointer(Operation &Op) {
    if (Op.getNumOperands() != 1 || Op.getNumResults() != 1)
      return executeUnsupported(&Op);

    Value Base = materializeOperand(Op.getOperand(0), Op);
    if (!tilePointerPointeeType(Base.getType()))
      return Op.emitError("tilelift lower requires memref2pointer base to map "
                          "to tt.ptr");

    Base = emitLocalContextBasePointer(Op.getLoc(), Base, Op);
    bindValue(Op.getResult(0), Base);
    EraseRoots.push_back(&Op);
    EraseRootSet.insert(&Op);
    return success();
  }

  LogicalResult executePolygeistSubindex(Operation &Op) {
    if (Op.getNumOperands() != 2 || Op.getNumResults() != 1)
      return executeUnsupported(&Op);

    Value Base = materializeOperand(Op.getOperand(0), Op);
    if (!tilePointerPointeeType(Base.getType()))
      return Op.emitError("tilelift lower requires polygeist.subindex base to "
                          "map to tt.ptr");

    Value Offset = materializeOperand(Op.getOperand(1), Op);
    auto SourceMemRefTy = dyn_cast<MemRefType>(Op.getOperand(0).getType());
    if (!SourceMemRefTy)
      return Op.emitError("tilelift lower requires polygeist.subindex source "
                          "to be a memref");
    auto ResultMemRefTy = dyn_cast<MemRefType>(Op.getResult(0).getType());
    if (!ResultMemRefTy)
      return Op.emitError("tilelift lower requires polygeist.subindex result "
                          "to be a memref");

    int64_t Stride = 1;
    for (int64_t Extent : SourceMemRefTy.getShape().drop_front()) {
      if (ShapedType::isDynamic(Extent))
        return Op.emitError("tilelift lower requires static polygeist.subindex "
                            "trailing source dimensions");
      Stride *= Extent;
    }
    if (Stride != 1) {
      Value Scale =
          Builder.create<arith::ConstantIndexOp>(Op.getLoc(), Stride);
      coerceBinaryOperands(Op.getLoc(), Offset, Scale, Op);
      Offset = Builder.create<arith::MulIOp>(Op.getLoc(), Offset, Scale)
                   .getResult();
    }

    Type ElementTy = ResultMemRefTy.getElementType();
    Type PtrTy =
        tilePointerTypeForAddPtr(Base.getType(), Offset.getType(), ElementTy, Op);
    Value Ptr =
        Builder.create<tile::AddPtrOp>(Op.getLoc(), PtrTy, Base, Offset)
            .getResult();
    bindValue(Op.getResult(0), Ptr);
    EraseRoots.push_back(&Op);
    EraseRootSet.insert(&Op);
    return success();
  }

  LogicalResult executeLLVMGEP(LLVM::GEPOp GEP) {
    Value Base = materializeOperand(GEP.getBase(), *GEP);
    if (!tilePointerPointeeType(Base.getType()))
      return GEP.emitError("tilelift lower requires llvm.getelementptr base to "
                           "map to tt.ptr");

    if (GEP.getIndices().size() != 1)
      return GEP.emitError("tilelift lower only supports single-index "
                           "llvm.getelementptr");

    Value Offset;
    auto Index = *GEP.getIndices().begin();
    if (auto Attr = dyn_cast<IntegerAttr>(Index)) {
      Offset = Builder.create<arith::ConstantIndexOp>(GEP.getLoc(),
                                                      Attr.getInt());
    } else {
      Offset = materializeOperand(cast<Value>(Index), *GEP);
    }

    Type ElementTy = tilePointerPointeeType(Base.getType());
    if (!ElementTy)
      return GEP.emitError("tilelift lower requires llvm.getelementptr base to "
                           "carry a tile pointee type");

    Type SourceElementTy = GEP.getSourceElementType();
    if (isI8(SourceElementTy) && !isI8(ElementTy)) {
      std::optional<uint64_t> Bytes = scalarByteWidth(ElementTy);
      if (!Bytes)
        return GEP.emitError("tilelift lower cannot scale byte-addressed "
                             "llvm.getelementptr for this pointee type");
      Offset = divideOffset(GEP.getLoc(), Offset, *Bytes, *GEP);
    } else if (SourceElementTy != ElementTy) {
      std::optional<uint64_t> SourceBytes = scalarByteWidth(SourceElementTy);
      std::optional<uint64_t> BaseBytes = scalarByteWidth(ElementTy);
      if (!SourceBytes || !BaseBytes || *SourceBytes != *BaseBytes)
        return GEP.emitError("tilelift lower only supports llvm.getelementptr "
                             "with matching source/base element types, "
                             "same-width source/base element types, or i8 "
                             "byte offsets");
    }

    Type PtrTy =
        tilePointerTypeForAddPtr(Base.getType(), Offset.getType(), ElementTy,
                                 *GEP);
    Value Ptr =
        Builder.create<tile::AddPtrOp>(GEP.getLoc(), PtrTy, Base, Offset)
            .getResult();
    bindValue(GEP.getResult(), Ptr);
    EraseRoots.push_back(GEP.getOperation());
    EraseRootSet.insert(GEP.getOperation());
    return success();
  }

  Value bitcastSameWidth(Location Loc, Value Input, Type TargetTy,
                         Operation &ErrorOp) {
    if (Input.getType() == TargetTy)
      return Input;
    std::optional<ArrayRef<int64_t>> SourceShape = rankedShape(Input.getType());
    std::optional<ArrayRef<int64_t>> TargetShape = rankedShape(TargetTy);
    if (SourceShape.has_value() != TargetShape.has_value() ||
        (SourceShape && !llvm::equal(*SourceShape, *TargetShape)))
      fail(ErrorOp, "tilelift lower cannot bitcast values with different shapes");
    Type SourceElementTy = elementTypeOrSelf(Input.getType());
    Type TargetElementTy = elementTypeOrSelf(TargetTy);
    std::optional<uint64_t> SourceBytes = scalarByteWidth(SourceElementTy);
    std::optional<uint64_t> TargetBytes = scalarByteWidth(TargetElementTy);
    if (!SourceBytes || !TargetBytes || *SourceBytes != *TargetBytes)
      fail(ErrorOp, "tilelift lower only supports same-width LLVM load/store "
                    "bitcasts");
    return Builder.create<arith::BitcastOp>(Loc, TargetTy, Input).getResult();
  }

  LogicalResult executeLLVMICmp(LLVM::ICmpOp ICmp) {
    LLVM::ICmpPredicate Predicate = ICmp.getPredicate();
    if (Predicate != LLVM::ICmpPredicate::eq &&
        Predicate != LLVM::ICmpPredicate::ne)
      return executeUnsupported(ICmp);

    auto IsNullPointer = [](Value V) {
      return V.getDefiningOp<LLVM::ZeroOp>() &&
             isa<LLVM::LLVMPointerType>(V.getType());
    };

    Value PointerOperand;
    if (IsNullPointer(ICmp.getLhs())) {
      PointerOperand = materializeOperand(ICmp.getRhs(), *ICmp);
    } else if (IsNullPointer(ICmp.getRhs())) {
      PointerOperand = materializeOperand(ICmp.getLhs(), *ICmp);
    } else {
      return executeUnsupported(ICmp);
    }

    if (!tilePointerPointeeType(PointerOperand.getType()))
      return ICmp.emitError("tilelift lower requires llvm.icmp null check "
                            "operand to map to tt.ptr");

    bool IsNonNull = Predicate == LLVM::ICmpPredicate::ne;
    Value Result = Builder.create<arith::ConstantOp>(
        ICmp.getLoc(), Builder.getI1Type(), Builder.getBoolAttr(IsNonNull));
    if (auto Shape = rankedShape(PointerOperand.getType()))
      Result = coerceToShape(ICmp.getLoc(), Result, *Shape, *ICmp);

    bindValue(ICmp.getResult(), Result);
    EraseRoots.push_back(ICmp.getOperation());
    EraseRootSet.insert(ICmp.getOperation());
    return success();
  }

  LogicalResult executeLLVMLoad(LLVM::LoadOp Load) {
    Value Ptr = materializeOperand(Load.getAddr(), *Load);
    Value Mask = CurrentMask.value_or(Value());
    coerceLoadOperands(Load.getLoc(), Ptr, Mask, *Load);

    Type PointeeTy = tilePointerPointeeType(Ptr.getType());
    Type ResultTy = tileValueTypeForPointer(Ptr.getType(), PointeeTy, *Load);
    auto TileLoad = Builder.create<tile::LoadOp>(
        Load.getLoc(), ResultTy, Ptr, Mask, Value(), tile::CacheModifier::NONE,
        tile::EvictionPolicy::NORMAL, false);
    Type LoadTy = tileValueTypeForPointer(Ptr.getType(), Load.getType(), *Load);
    bindValue(Load.getResult(),
              bitcastSameWidth(Load.getLoc(), TileLoad.getResult(), LoadTy,
                               *Load));
    EraseRoots.push_back(Load.getOperation());
    EraseRootSet.insert(Load.getOperation());
    return success();
  }

  LogicalResult executeLLVMStore(LLVM::StoreOp Store) {
    if (ContextStack.empty())
      return Store.emitError("tilelift lower requires llvm.store in a thread "
                             "context");

    Value Ptr = materializeOperand(Store.getAddr(), *Store);
    Value Stored = materializeOperand(Store.getValue(), *Store);
    Value Mask = CurrentMask.value_or(Value());
    Type PointeeTy = tilePointerPointeeType(Ptr.getType());
    Type StoredTy = tileValueTypeForPointer(Ptr.getType(), PointeeTy, *Store);
    Stored = bitcastSameWidth(Store.getLoc(), Stored, StoredTy, *Store);
    coerceStoreOperands(Store.getLoc(), Ptr, Stored, Mask, PointeeTy, *Store);

    Builder.create<tile::StoreOp>(Store.getLoc(), Ptr, Stored, Mask,
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    EraseRoots.push_back(Store.getOperation());
    EraseRootSet.insert(Store.getOperation());
    return success();
  }

  bool isConstantInt(Value V, int64_t Expected) const {
    std::optional<int64_t> Value = constantIntValue(V);
    return Value && *Value == Expected;
  }

  bool predicateContainsOneTripGuard(Value Predicate,
                                     BlockArgument Counter) const {
    if (auto And = Predicate.getDefiningOp<arith::AndIOp>())
      return predicateContainsOneTripGuard(And.getLhs(), Counter) ||
             predicateContainsOneTripGuard(And.getRhs(), Counter);

    auto Cmp = Predicate.getDefiningOp<arith::CmpIOp>();
    if (!Cmp)
      return false;
    if ((Cmp.getPredicate() == arith::CmpIPredicate::slt ||
         Cmp.getPredicate() == arith::CmpIPredicate::ult) &&
        Cmp.getLhs() == Counter && isConstantInt(Cmp.getRhs(), 1))
      return true;
    return false;
  }

  bool isIncrementOf(Value V, Value Base) const {
    auto Add = V.getDefiningOp<arith::AddIOp>();
    if (!Add)
      return false;
    return (Add.getLhs() == Base && isConstantInt(Add.getRhs(), 1)) ||
           (Add.getRhs() == Base && isConstantInt(Add.getLhs(), 1));
  }

  std::optional<unsigned> forwardedIndexForBeforeArg(scf::ConditionOp Condition,
                                                     BlockArgument Arg) const {
    for (auto It : llvm::enumerate(Condition.getArgs())) {
      if (It.value() == Arg)
        return It.index();
    }
    return std::nullopt;
  }

  bool isAtMostOneScfWhile(scf::WhileOp While) const {
    if (!While.getBefore().hasOneBlock() || !While.getAfter().hasOneBlock())
      return false;

    auto Condition =
        dyn_cast<scf::ConditionOp>(While.getBeforeBody()->getTerminator());
    auto Yield = dyn_cast<scf::YieldOp>(While.getAfterBody()->getTerminator());
    if (!Condition || !Yield)
      return false;

    for (auto It : llvm::enumerate(While.getBeforeBody()->getArguments())) {
      BlockArgument BeforeArg = It.value();
      if (!isConstantInt(While.getOperand(It.index()), 0))
        continue;
      if (!predicateContainsOneTripGuard(Condition.getCondition(), BeforeArg))
        continue;

      std::optional<unsigned> ForwardedIndex =
          forwardedIndexForBeforeArg(Condition, BeforeArg);
      if (!ForwardedIndex || *ForwardedIndex >=
                                While.getAfterBody()->getNumArguments())
        continue;

      BlockArgument AfterArg =
          While.getAfterBody()->getArgument(*ForwardedIndex);
      if (It.index() < Yield.getNumOperands() &&
          isIncrementOf(Yield.getOperand(It.index()), AfterArg))
        return true;
    }
    return false;
  }

  struct WhileBeforeState {
    Value Condition;
    SmallVector<Value, 4> Forwarded;
  };

  FailureOr<WhileBeforeState> evaluateWhileBefore(scf::WhileOp While,
                                                  ValueRange BeforeValues) {
    Block &Before = *While.getBeforeBody();
    if (Before.getNumArguments() != BeforeValues.size())
      return failure();

    SmallVector<std::pair<Value, std::optional<Value>>, 4> SavedBindings;
    for (auto It : llvm::zip_equal(Before.getArguments(), BeforeValues)) {
      saveBinding(std::get<0>(It), SavedBindings);
      bindValue(std::get<0>(It), std::get<1>(It));
    }

    for (Operation &Op : llvm::make_early_inc_range(Before.without_terminator())) {
      alignInsertionPointBefore(Op);
      if (failed(executeOperation(Op))) {
        restoreBindings(SavedBindings);
        return failure();
      }
    }

    auto Condition = dyn_cast<scf::ConditionOp>(Before.getTerminator());
    if (!Condition) {
      restoreBindings(SavedBindings);
      return failure();
    }

    WhileBeforeState State;
    State.Condition = materializeOperand(Condition.getCondition(), *While);
    for (Value Operand : Condition.getArgs())
      State.Forwarded.push_back(materializeOperand(Operand, *While));

    restoreBindings(SavedBindings);
    return State;
  }

  LogicalResult executeNoResultScfWhile(scf::WhileOp While) {
    if (While.getNumResults() != 0 || !While.getInits().empty() ||
        !While.getBefore().hasOneBlock() || !While.getAfter().hasOneBlock())
      return executeUnsupported(While);

    auto Condition =
        dyn_cast<scf::ConditionOp>(While.getBeforeBody()->getTerminator());
    auto Yield = dyn_cast<scf::YieldOp>(While.getAfterBody()->getTerminator());
    if (!Condition || Condition.getNumOperands() != 1 ||
        Condition.getArgs().size() != 0 || !Yield ||
        Yield.getNumOperands() != 0)
      return executeUnsupported(While);

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == While->getBlock())
      Builder.setInsertionPoint(While);

    auto NewWhile =
        Builder.create<scf::WhileOp>(While.getLoc(), TypeRange{}, ValueRange{});

    Block *NewBefore = Builder.createBlock(&NewWhile.getBefore());
    Builder.setInsertionPointToStart(NewBefore);
    if (failed(executeRegion(While.getBefore())))
      return failure();
    Value ConditionValue = materializeOperand(Condition.getCondition(), *While);
    if (isa<ShapedType>(ConditionValue.getType()))
      return While.emitError(
          "tilelift lower requires scalar scf.while condition");
    Builder.create<scf::ConditionOp>(Condition.getLoc(), ConditionValue,
                                     ValueRange{});

    Block *NewAfter = Builder.createBlock(&NewWhile.getAfter());
    Builder.setInsertionPointToStart(NewAfter);
    if (failed(executeRegion(While.getAfter())))
      return failure();
    Builder.create<scf::YieldOp>(Yield.getLoc());

    EraseRoots.push_back(While.getOperation());
    EraseRootSet.insert(While.getOperation());
    Builder.setInsertionPointAfter(NewWhile);
    return success();
  }

  LogicalResult executeScfWhile(scf::WhileOp While) {
    if (!isAtMostOneScfWhile(While)) {
      if (While.getNumResults() == 0 && While.getInits().empty())
        return executeNoResultScfWhile(While);
      return executeUnsupported(While);
    }

    SmallVector<Value, 4> InitialBefore = lowerLoopInits(While.getInits(), *While);

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == While->getBlock())
      Builder.setInsertionPoint(While);

    FailureOr<WhileBeforeState> Initial =
        evaluateWhileBefore(While, InitialBefore);
    if (failed(Initial))
      return failure();

    Block &After = *While.getAfterBody();
    auto Yield = dyn_cast<scf::YieldOp>(After.getTerminator());
    if (!Yield)
      return executeUnsupported(While);

    SmallVector<std::pair<Value, std::optional<Value>>, 4> SavedBindings;
    for (auto It : llvm::zip_equal(After.getArguments(), Initial->Forwarded)) {
      saveBinding(std::get<0>(It), SavedBindings);
      bindValue(std::get<0>(It), std::get<1>(It));
    }

    std::optional<Value> SavedMask = CurrentMask;
    CurrentMask = combinePredicates(While.getLoc(), SavedMask, Initial->Condition);
    for (Operation &Op : llvm::make_early_inc_range(After.without_terminator())) {
      alignInsertionPointBefore(Op);
      if (failed(executeOperation(Op))) {
        CurrentMask = SavedMask;
        restoreBindings(SavedBindings);
        return failure();
      }
    }

    SmallVector<Value, 4> NextBefore;
    for (Value Operand : Yield.getOperands())
      NextBefore.push_back(materializeOperand(Operand, *While));
    CurrentMask = SavedMask;
    restoreBindings(SavedBindings);

    FailureOr<WhileBeforeState> AfterOne = evaluateWhileBefore(While, NextBefore);
    if (failed(AfterOne))
      return failure();

    if (Initial->Forwarded.size() != While.getNumResults() ||
        AfterOne->Forwarded.size() != While.getNumResults())
      return executeUnsupported(While);

    for (auto It : llvm::seq<unsigned>(0, While.getNumResults())) {
      Value ThenValue = AfterOne->Forwarded[It];
      Value ElseValue = Initial->Forwarded[It];
      coerceBinaryOperands(While.getLoc(), ThenValue, ElseValue, *While);
      Value Condition = Initial->Condition;
      if (auto Shape = rankedShape(ThenValue.getType()))
        Condition = coerceToShape(While.getLoc(), Condition, *Shape, *While);
      Value Result = Builder.create<arith::SelectOp>(
          While.getLoc(), Condition, ThenValue, ElseValue);
      bindValue(While.getResult(It), Result);
    }

    EraseRoots.push_back(While.getOperation());
    EraseRootSet.insert(While.getOperation());
    return success();
  }

  LogicalResult executeScfIf(scf::IfOp If) {
    if (ContextStack.empty())
      return executeScalarScfIf(If);
    if (If.getNumResults() == 0) {
      if (If.getThenRegion().empty() || !If.getThenRegion().hasOneBlock())
        return executeUnsupported(If);
      if (!If.getElseRegion().empty() && !If.getElseRegion().hasOneBlock())
        return executeUnsupported(If);

      OpBuilder::InsertionGuard Guard(Builder);
      Value Condition = materializeOperand(If.getCondition(), *If);
      std::optional<Value> SavedMask = CurrentMask;

      CurrentMask = combinePredicates(If.getLoc(), SavedMask, Condition);
      if (failed(executeRegion(If.getThenRegion())))
        return failure();

      if (!If.getElseRegion().empty()) {
        Value True = Builder.create<arith::ConstantOp>(
            If.getLoc(), Builder.getI1Type(), Builder.getBoolAttr(true));
        if (auto Shape = rankedShape(Condition.getType()))
          True = coerceToShape(If.getLoc(), True, *Shape, *If);
        Value ElseCondition =
            Builder.create<arith::XOrIOp>(If.getLoc(), Condition, True);
        CurrentMask = combinePredicates(If.getLoc(), SavedMask, ElseCondition);
        if (failed(executeRegion(If.getElseRegion())))
          return failure();
      }

      CurrentMask = SavedMask;
      EraseRoots.push_back(If.getOperation());
      EraseRootSet.insert(If.getOperation());
      return success();
    }

    if (If.getNumResults() == 0 || If.getThenRegion().empty() ||
        If.getElseRegion().empty())
      return executeUnsupported(If);
    if (!If.getThenRegion().hasOneBlock() || !If.getElseRegion().hasOneBlock())
      return executeUnsupported(If);

    auto ThenYield =
        dyn_cast<scf::YieldOp>(If.getThenRegion().front().getTerminator());
    auto ElseYield =
        dyn_cast<scf::YieldOp>(If.getElseRegion().front().getTerminator());
    if (!ThenYield || !ElseYield ||
        ThenYield.getNumOperands() != If.getNumResults() ||
        ElseYield.getNumOperands() != If.getNumResults())
      return executeUnsupported(If);

    OpBuilder::InsertionGuard Guard(Builder);
    Value Condition = materializeOperand(If.getCondition(), *If);
    std::optional<Value> SavedMask = CurrentMask;

    CurrentMask = combinePredicates(If.getLoc(), SavedMask, Condition);
    if (failed(executeRegion(If.getThenRegion())))
      return failure();
    SmallVector<Value, 4> ThenValues;
    ThenValues.reserve(If.getNumResults());
    for (Value Operand : ThenYield.getOperands())
      ThenValues.push_back(materializeOperand(Operand, *If));

    Value True = Builder.create<arith::ConstantOp>(
        If.getLoc(), Builder.getI1Type(), Builder.getBoolAttr(true));
    if (auto Shape = rankedShape(Condition.getType()))
      True = coerceToShape(If.getLoc(), True, *Shape, *If);
    Value ElseCondition =
        Builder.create<arith::XOrIOp>(If.getLoc(), Condition, True);
    CurrentMask = combinePredicates(If.getLoc(), SavedMask, ElseCondition);
    if (failed(executeRegion(If.getElseRegion())))
      return failure();
    SmallVector<Value, 4> ElseValues;
    ElseValues.reserve(If.getNumResults());
    for (Value Operand : ElseYield.getOperands())
      ElseValues.push_back(materializeOperand(Operand, *If));

    CurrentMask = SavedMask;
    for (auto It : llvm::enumerate(If.getResults())) {
      Value ThenValue = ThenValues[It.index()];
      Value ElseValue = ElseValues[It.index()];
      coerceBinaryOperands(If.getLoc(), ThenValue, ElseValue, *If);
      Value ResultCondition = Condition;
      std::optional<SmallVector<int64_t, 4>> ResultShape;
      if (auto Shape = rankedShape(ThenValue.getType()))
        ResultShape = SmallVector<int64_t, 4>(Shape->begin(), Shape->end());
      else if (auto Shape = rankedShape(ResultCondition.getType()))
        ResultShape = SmallVector<int64_t, 4>(Shape->begin(), Shape->end());
      if (ResultShape) {
        ThenValue = coerceToShape(If.getLoc(), ThenValue, *ResultShape, *If);
        ElseValue = coerceToShape(If.getLoc(), ElseValue, *ResultShape, *If);
        ResultCondition = coerceToShape(If.getLoc(), ResultCondition,
                                        *ResultShape, *If);
      }

      Value Result = Builder.create<arith::SelectOp>(
          If.getLoc(), ResultCondition, ThenValue, ElseValue);
      bindValue(It.value(), Result);
    }

    EraseRoots.push_back(If.getOperation());
    EraseRootSet.insert(If.getOperation());
    return success();
  }

  LogicalResult executeScalarScfIf(scf::IfOp If) {
    if (If.getNumResults() != 0)
      return If.emitError("tilelift lower unsupported scalar scf.if results");
    if (If.getThenRegion().empty() || !If.getThenRegion().hasOneBlock())
      return executeUnsupported(If);
    if (!If.getElseRegion().empty() && !If.getElseRegion().hasOneBlock())
      return executeUnsupported(If);

    OpBuilder::InsertionGuard Guard(Builder);
    if (Builder.getInsertionBlock() == If->getBlock())
      Builder.setInsertionPoint(If);

    Value Condition = materializeOperand(If.getCondition(), *If);
    std::optional<Value> SavedMask = CurrentMask;
    bool SavedForceClone = ForceCloneScalarOps;
    ForceCloneScalarOps = true;

    CurrentMask = combinePredicates(If.getLoc(), SavedMask, Condition);
    if (failed(executeRegion(If.getThenRegion())))
      return failure();

    if (!If.getElseRegion().empty()) {
      Value True = Builder.create<arith::ConstantOp>(
          If.getLoc(), Builder.getI1Type(), Builder.getBoolAttr(true));
      if (auto Shape = rankedShape(Condition.getType()))
        True = coerceToShape(If.getLoc(), True, *Shape, *If);
      Value ElseCondition =
          Builder.create<arith::XOrIOp>(If.getLoc(), Condition, True);
      CurrentMask = combinePredicates(If.getLoc(), SavedMask, ElseCondition);
      if (failed(executeRegion(If.getElseRegion())))
        return failure();
    }

    ForceCloneScalarOps = SavedForceClone;
    CurrentMask = SavedMask;
    EraseRoots.push_back(If.getOperation());
    EraseRootSet.insert(If.getOperation());
    return success();
  }

  LogicalResult executePointwise(Operation &Op) {
    LogicalResult Supported = llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
        .Case<arith::ConstantOp, arith::IndexCastOp, arith::ExtFOp,
              arith::TruncFOp, arith::ExtSIOp, arith::ExtUIOp,
              arith::TruncIOp, arith::SIToFPOp, arith::FPToSIOp,
              arith::FPToUIOp, arith::BitcastOp, arith::AddIOp,
              arith::AddFOp, arith::SubIOp, arith::SubFOp,
              arith::MulIOp, arith::MulFOp, arith::MaxSIOp,
              arith::MinSIOp, arith::MaximumFOp, arith::MinimumFOp,
              arith::DivSIOp, arith::DivUIOp, arith::DivFOp,
              arith::RemSIOp, arith::RemUIOp,
              arith::XOrIOp, arith::AndIOp, arith::OrIOp, arith::ShLIOp,
              arith::ShRSIOp, arith::ShRUIOp, arith::NegFOp,
              arith::CmpIOp, arith::CmpFOp, arith::SelectOp, math::PowFOp,
              math::AbsFOp, math::ExpOp, math::SqrtOp, math::LogOp,
              math::SinOp, math::CosOp, math::TanhOp, math::ErfOp,
              math::RoundEvenOp>([](auto) {
              return success();
            })
        .Default([&](Operation *Unsupported) {
          Unsupported->emitError(
              "tilelift lower does not handle this op in thread context yet");
          return failure();
        });
    if (failed(Supported))
      return failure();

    SmallVector<Value, 4> Operands;
    Operands.reserve(Op.getNumOperands());
    std::optional<SmallVector<int64_t, 4>> TargetShape;

    for (Value Operand : Op.getOperands()) {
      Value Materialized = materializeOperand(Operand, Op);
      if (std::optional<ArrayRef<int64_t>> Shape =
              rankedShape(Materialized.getType())) {
        if (!TargetShape)
          TargetShape = SmallVector<int64_t, 4>(Shape->begin(), Shape->end());
        else if (!llvm::equal(*TargetShape, *Shape))
          return Op.emitError("tilelift lower found mismatched tile shapes");
      }
      Operands.push_back(Materialized);
    }

    if (TargetShape) {
      for (Value &Operand : Operands) {
        Operand = coerceToShape(Op.getLoc(), Operand, *TargetShape, Op);
      }
    }

    SmallVector<Type, 4> ResultTypes;
    ResultTypes.reserve(Op.getNumResults());
    for (Type ResultTy : Op.getResultTypes()) {
      if (TargetShape && isTileScalarType(ResultTy))
        ResultTypes.push_back(RankedTensorType::get(*TargetShape, ResultTy));
      else
        ResultTypes.push_back(ResultTy);
    }

    OperationState State(Op.getLoc(), Op.getName());
    State.addOperands(Operands);
    State.addTypes(ResultTypes);
    State.addAttributes(Op.getAttrs());
    Operation *NewOp = Builder.create(State);

    for (auto It : llvm::zip_equal(Op.getResults(), NewOp->getResults()))
      bindValue(std::get<0>(It), std::get<1>(It));
    EraseRoots.push_back(&Op);
    EraseRootSet.insert(&Op);
    return success();
  }

  LogicalResult executeCall(func::CallOp Call) {
    StringRef Callee = Call.getCallee();
    if (Callee == "__nv_fmaxf")
      return executeBinaryCall<arith::MaximumFOp>(Call);
    if (Callee == "__nv_fminf")
      return executeBinaryCall<arith::MinimumFOp>(Call);
    if (Callee == "__nv_fmaf" || Callee == "__nv_fmaf_rn")
      return executeFmaCall(Call);
    if (Callee == "__nv_max")
      return executeBinaryCall<arith::MaxSIOp>(Call);
    if (Callee == "__nv_min")
      return executeBinaryCall<arith::MinSIOp>(Call);
    if (Callee == "__nv_fast_expf")
      return executeUnaryCall<math::ExpOp>(Call, /*FastMath=*/true);
    if (Callee == "__nv_expf")
      return executeUnaryCall<math::ExpOp>(Call);
    if (Callee == "__nv_logf")
      return executeUnaryCall<math::LogOp>(Call);
    if (Callee == "__nv_floorf")
      return executeUnaryCall<math::FloorOp>(Call);
    if (Callee == "__nv_sqrtf")
      return executeUnaryCall<math::SqrtOp>(Call);
    if (Callee == "__nv_tanhf")
      return executeUnaryCall<math::TanhOp>(Call);
    if (Callee == "__nv_erff" || Callee == "erff")
      return executeUnaryCall<math::ErfOp>(Call);
    if (Callee == "__nv_sinf")
      return executeUnaryCall<math::SinOp>(Call);
    if (Callee == "__nv_cosf")
      return executeUnaryCall<math::CosOp>(Call);
    if (Callee == "nearbyintf" || Callee == "__nv_nearbyintf")
      return executeUnaryCall<math::RoundEvenOp>(Call);
    if (Callee == "__nv_rsqrtf")
      return executeRsqrtCall(Call);
    if (Callee == "__nv_float_as_uint" || Callee == "__nv_uint_as_float")
      return executeBitcastCall(Call);
    if (Callee == "__nvvm_ldg_f")
      return executeNvvmLdgF(Call);
    if (Callee == "__nvvm_shfl_sync_idx_f32")
      return executeNvvmShflSyncIdx(Call);
    if (Callee == "__builtin_inff")
      return executeInfCall(Call);
    return executeUnsupported(Call);
  }

  bool isUniformOnLaneAxis(Value V) const {
    if (!isa<ShapedType>(V.getType()))
      return true;
    if (V.getDefiningOp<tile::SplatOp>())
      return true;

    if (auto Expand = V.getDefiningOp<tile::ExpandDimsOp>()) {
      if (!ContextStack.empty() &&
          Expand.getAxis() == static_cast<int64_t>(ContextStack.back().LaneAxis))
        return true;
      return isUniformOnLaneAxis(Expand.getSrc());
    }

    if (auto Broadcast = V.getDefiningOp<tile::BroadcastOp>()) {
      if (ContextStack.empty())
        return false;
      unsigned Axis = ContextStack.back().LaneAxis;
      auto SrcTy = dyn_cast<RankedTensorType>(Broadcast.getSrc().getType());
      if (!SrcTy)
        return true;
      if (Axis < static_cast<unsigned>(SrcTy.getRank()) &&
          SrcTy.getDimSize(Axis) == 1)
        return true;
    }

    return false;
  }

  LogicalResult executeNvvmShflSyncIdx(func::CallOp Call) {
    if (Call.getNumOperands() != 4 || Call.getNumResults() != 1)
      return executeUnsupported(Call);
    std::optional<int64_t> SourceLane = constantIntValue(Call.getOperand(2));
    if (!SourceLane || *SourceLane != 0)
      return executeUnsupported(Call);

    Value Src = materializeOperand(Call.getOperand(1), *Call);
    if (!isUniformOnLaneAxis(Src))
      return executeUnsupported(Call);
    bindValue(Call.getResult(0), Src);
    EraseRoots.push_back(Call.getOperation());
    EraseRootSet.insert(Call.getOperation());
    return success();
  }

  LogicalResult executeNvvmLdgF(func::CallOp Call) {
    if (Call.getNumOperands() != 1 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    Value Ptr = materializeOperand(Call.getOperand(0), *Call);
    Value Mask = CurrentMask.value_or(Value());
    coerceLoadOperands(Call.getLoc(), Ptr, Mask, *Call);

    Type ResultTy =
        tileValueTypeForPointer(Ptr.getType(), Call.getResult(0).getType(), *Call);
    auto Load = Builder.create<tile::LoadOp>(
        Call.getLoc(), ResultTy, Ptr, Mask, Value(), tile::CacheModifier::CA,
        tile::EvictionPolicy::NORMAL, false);
    bindValue(Call.getResult(0), Load.getResult());
    return success();
  }

  template <typename OpTy>
  LogicalResult executeBinaryCall(func::CallOp Call) {
    if (Call.getNumOperands() != 2 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    Value Lhs = materializeOperand(Call.getOperand(0), *Call);
    Value Rhs = materializeOperand(Call.getOperand(1), *Call);
    coerceBinaryOperands(Call.getLoc(), Lhs, Rhs, *Call);
    Value Result = Builder.create<OpTy>(Call.getLoc(), Lhs, Rhs).getResult();
    bindValue(Call.getResult(0), Result);
    return success();
  }

  LogicalResult executeFmaCall(func::CallOp Call) {
    if (Call.getNumOperands() != 3 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    Value Lhs = materializeOperand(Call.getOperand(0), *Call);
    Value Rhs = materializeOperand(Call.getOperand(1), *Call);
    Value Acc = materializeOperand(Call.getOperand(2), *Call);
    coerceBinaryOperands(Call.getLoc(), Lhs, Rhs, *Call);
    coerceBinaryOperands(Call.getLoc(), Lhs, Acc, *Call);
    coerceBinaryOperands(Call.getLoc(), Rhs, Acc, *Call);
    Value Result = Builder.create<math::FmaOp>(Call.getLoc(), Lhs, Rhs, Acc)
                       .getResult();
    bindValue(Call.getResult(0), Result);
    return success();
  }

  template <typename OpTy>
  LogicalResult executeUnaryCall(func::CallOp Call, bool FastMath = false) {
    if (Call.getNumOperands() != 1 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    Value Input = materializeOperand(Call.getOperand(0), *Call);
    auto NewOp = Builder.create<OpTy>(Call.getLoc(), Input);
    if (FastMath)
      NewOp->setAttr("tilelift.fast_math", Builder.getUnitAttr());
    Value Result = NewOp.getResult();
    bindValue(Call.getResult(0), Result);
    return success();
  }

  LogicalResult executeRsqrtCall(func::CallOp Call) {
    if (Call.getNumOperands() != 1 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    Value Input = materializeOperand(Call.getOperand(0), *Call);
    Value Sqrt = Builder.create<math::SqrtOp>(Call.getLoc(), Input).getResult();

    Type ElementTy = getElementTypeOrSelf(Input.getType());
    if (!isa<FloatType>(ElementTy))
      return Call.emitError("tilelift lower requires floating point rsqrt");
    Value One = Builder.create<arith::ConstantOp>(
        Call.getLoc(), ElementTy,
        Builder.getFloatAttr(cast<FloatType>(ElementTy), 1.0));
    if (auto Shape = rankedShape(Input.getType()))
      One = coerceToShape(Call.getLoc(), One, *Shape, *Call);

    Value Result = Builder.create<arith::DivFOp>(Call.getLoc(), One, Sqrt);
    bindValue(Call.getResult(0), Result);
    return success();
  }

  LogicalResult executeBitcastCall(func::CallOp Call) {
    if (Call.getNumOperands() != 1 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    Value Input = materializeOperand(Call.getOperand(0), *Call);
    Type ResultTy = Call.getResult(0).getType();
    if (auto Shape = rankedShape(Input.getType()))
      ResultTy = RankedTensorType::get(*Shape, ResultTy);

    Value Result =
        Builder.create<arith::BitcastOp>(Call.getLoc(), ResultTy, Input)
            .getResult();
    bindValue(Call.getResult(0), Result);
    return success();
  }

  LogicalResult executeInfCall(func::CallOp Call) {
    if (Call.getNumOperands() != 0 || Call.getNumResults() != 1)
      return executeUnsupported(Call);

    auto FloatTy = dyn_cast<FloatType>(Call.getResult(0).getType());
    if (!FloatTy)
      return Call.emitError("tilelift lower requires floating point infinity");

    FloatAttr InfAttr = Builder.getFloatAttr(
        FloatTy, llvm::APFloat::getInf(FloatTy.getFloatSemantics()));
    Value Result =
        Builder.create<arith::ConstantOp>(Call.getLoc(), FloatTy, InfAttr)
            .getResult();
    bindValue(Call.getResult(0), Result);
    return success();
  }

  [[noreturn]] void fail(Operation &Op, StringRef Message) {
    Op.emitError() << Message;
    std::exit(1);
  }

  Value materializeOperand(Value Old, Operation &ErrorOp) {
    auto It = ValueMap.find(Old);
    if (It != ValueMap.end())
      return It->second;

    if (!isDefinedInCurrentThreadContext(Old))
      return Old;

    fail(ErrorOp, "tilelift lower missing lifted value for operand");
  }

  bool isDefinedInCurrentThreadContext(Value Value) const {
    if (ContextStack.empty())
      return false;
    Operation *Scope = ContextStack.back().Scope;
    if (auto Arg = dyn_cast<BlockArgument>(Value))
      return Arg.getOwner()->getParentOp() == Scope;
    Operation *Def = Value.getDefiningOp();
    return Def && Scope->isAncestor(Def);
  }

  Value coerceToShape(Location Loc, Value Input, ArrayRef<int64_t> Shape,
                      Operation &ErrorOp) {
    if (auto TensorTy = dyn_cast<RankedTensorType>(Input.getType())) {
      if (llvm::equal(TensorTy.getShape(), Shape))
        return Input;
      fail(ErrorOp, "tilelift lower cannot reshape tile operand yet");
    }

    if (isa<ShapedType>(Input.getType()))
      fail(ErrorOp, "tilelift lower can only splat scalar values");

    Type ResultTy = RankedTensorType::get(Shape, Input.getType());
    return Builder.create<tile::SplatOp>(Loc, ResultTy, Input).getResult();
  }

  Value coerceValueToType(Location Loc, Value Input, Type TargetTy,
                          Operation &ErrorOp) {
    if (Input.getType() == TargetTy)
      return Input;
    if (auto TargetTensor = dyn_cast<RankedTensorType>(TargetTy))
      return coerceToShape(Loc, Input, TargetTensor.getShape(), ErrorOp);
    ErrorOp.emitError() << "tilelift lower cannot coerce value for op "
                        << ErrorOp.getName() << " from type "
                        << Input.getType() << " to target type " << TargetTy;
    std::exit(1);
  }

  void coerceBinaryOperands(Location Loc, Value &Lhs, Value &Rhs,
                            Operation &ErrorOp) {
    std::optional<ArrayRef<int64_t>> LhsShape = rankedShape(Lhs.getType());
    std::optional<ArrayRef<int64_t>> RhsShape = rankedShape(Rhs.getType());
    if (!LhsShape && !RhsShape)
      return;
    if (LhsShape && RhsShape) {
      if (llvm::equal(*LhsShape, *RhsShape))
        return;
      fail(ErrorOp, "tilelift lower found mismatched tile shapes");
    }

    ArrayRef<int64_t> Shape = LhsShape ? *LhsShape : *RhsShape;
    if (!LhsShape)
      Lhs = coerceToShape(Loc, Lhs, Shape, ErrorOp);
    if (!RhsShape)
      Rhs = coerceToShape(Loc, Rhs, Shape, ErrorOp);
  }

  LinearIndexForm normalizeLinearForm(LinearIndexForm Form) {
    llvm::sort(Form.Terms, [](const LinearIndexTerm &Lhs,
                              const LinearIndexTerm &Rhs) {
      if (Lhs.Varying != Rhs.Varying)
        return Lhs.Varying;
      bool LhsShaped = isa<ShapedType>(Lhs.Val.getType());
      bool RhsShaped = isa<ShapedType>(Rhs.Val.getType());
      if (LhsShaped != RhsShaped)
        return LhsShaped;
      return Lhs.Val.getAsOpaquePointer() < Rhs.Val.getAsOpaquePointer();
    });

    SmallVector<LinearIndexTerm, 4> Terms;
    for (const LinearIndexTerm &Term : Form.Terms) {
      if (Term.Coeff == 0)
        continue;
      if (!Terms.empty() && Terms.back().Val == Term.Val) {
        Terms.back().Coeff += Term.Coeff;
        Terms.back().Varying |= Term.Varying;
        if (Terms.back().Coeff == 0)
          Terms.pop_back();
        continue;
      }
      Terms.push_back(Term);
    }
    Form.Terms = std::move(Terms);
    return Form;
  }

  LinearIndexForm addLinearForms(LinearIndexForm Lhs, LinearIndexForm Rhs) {
    Lhs.Constant += Rhs.Constant;
    llvm::append_range(Lhs.Terms, Rhs.Terms);
    return normalizeLinearForm(std::move(Lhs));
  }

  LinearIndexForm scaleLinearForm(LinearIndexForm Form, int64_t Scale) {
    Form.Constant *= Scale;
    for (LinearIndexTerm &Term : Form.Terms)
      Term.Coeff *= Scale;
    return normalizeLinearForm(std::move(Form));
  }

  std::optional<int64_t>
  constantUpperBoundForLinearForm(const LinearIndexForm &Form) const {
    int64_t Upper = Form.Constant;
    for (const LinearIndexTerm &Term : Form.Terms) {
      std::optional<int64_t> TermBound =
          Term.Coeff >= 0 ? constantUpperBound(Term.Val)
                          : constantLowerBound(Term.Val);
      if (!TermBound)
        return std::nullopt;
      Upper += Term.Coeff * *TermBound;
    }
    return Upper;
  }

  std::optional<int64_t> staticFlatShape(DenseI64ArrayAttr Shape) const {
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

  bool isConstantLinearForm(const LinearIndexForm &Form) const {
    return Form.Terms.empty();
  }

  LinearIndexForm linearFormForValue(Value Val) {
    auto It = LinearValueForms.find(Val);
    if (It != LinearValueForms.end())
      return It->second;
    LinearIndexForm Form;
    Form.Terms.push_back({Val, 1});
    return Form;
  }

  LinearIndexForm linearFormForAffineOperand(Value Old, Operation &ErrorOp) {
    Value Materialized = materializeOperand(Old, ErrorOp);
    auto It = LinearValueForms.find(Materialized);
    if (It != LinearValueForms.end())
      return It->second;

    LinearIndexForm Form;
    Form.Terms.push_back({Materialized, 1, isa<ShapedType>(Materialized.getType())});
    return Form;
  }

  std::optional<LinearIndexForm>
  affineExprLinearForm(AffineExpr Expr, ValueRange MapOperands,
                       unsigned NumDims, Operation &ErrorOp) {
    if (auto Constant = Expr.dyn_cast<AffineConstantExpr>()) {
      LinearIndexForm Form;
      Form.Constant = Constant.getValue();
      return Form;
    }

    if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
      if (Dim.getPosition() >= NumDims || Dim.getPosition() >= MapOperands.size())
        fail(ErrorOp, "tilelift lower affine dim out of range");
      return linearFormForAffineOperand(MapOperands[Dim.getPosition()],
                                        ErrorOp);
    }

    if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
      unsigned OperandIndex = NumDims + Symbol.getPosition();
      if (OperandIndex >= MapOperands.size())
        fail(ErrorOp, "tilelift lower affine symbol out of range");
      return linearFormForAffineOperand(MapOperands[OperandIndex], ErrorOp);
    }

    auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
    if (!Binary)
      return std::nullopt;

    std::optional<LinearIndexForm> Lhs =
        affineExprLinearForm(Binary.getLHS(), MapOperands, NumDims, ErrorOp);
    std::optional<LinearIndexForm> Rhs =
        affineExprLinearForm(Binary.getRHS(), MapOperands, NumDims, ErrorOp);
    if (!Lhs || !Rhs)
      return std::nullopt;

    switch (Expr.getKind()) {
    case AffineExprKind::Add:
      return addLinearForms(std::move(*Lhs), std::move(*Rhs));
    case AffineExprKind::Mul:
      if (isConstantLinearForm(*Lhs))
        return scaleLinearForm(std::move(*Rhs), Lhs->Constant);
      if (isConstantLinearForm(*Rhs))
        return scaleLinearForm(std::move(*Lhs), Rhs->Constant);
      return std::nullopt;
    default:
      return std::nullopt;
    }
  }

  std::string linearFormKey(const LinearIndexForm &Input) {
    LinearIndexForm Form = normalizeLinearForm(Input);
    std::string Storage;
    llvm::raw_string_ostream OS(Storage);
    OS << Builder.getInsertionBlock() << ":c" << Form.Constant;
    for (const LinearIndexTerm &Term : Form.Terms)
      OS << ":" << Term.Val.getAsOpaquePointer() << "*" << Term.Coeff << ":"
         << (Term.Varying ? "v" : "u");
    return Storage;
  }

  Value emitIntegerConstant(Location Loc, int64_t Value) {
    return Builder.create<arith::ConstantIndexOp>(Loc, Value).getResult();
  }

  Value lowerLinearForm(Location Loc, LinearIndexForm Form,
                        Operation &ErrorOp) {
    Form = normalizeLinearForm(std::move(Form));
    std::string Key = linearFormKey(Form);
    auto Cached = LinearValueCache.find(Key);
    if (Cached != LinearValueCache.end())
      return Cached->second;

    Value Result;
    for (const LinearIndexTerm &Term : Form.Terms) {
      Value TermValue = Term.Val;
      if (Term.Coeff != 1) {
        Value Coeff = emitIntegerConstant(Loc, Term.Coeff);
        coerceBinaryOperands(Loc, TermValue, Coeff, ErrorOp);
        TermValue =
            Builder.create<arith::MulIOp>(Loc, TermValue, Coeff).getResult();
      }

      if (!Result) {
        Result = TermValue;
      } else {
        coerceBinaryOperands(Loc, Result, TermValue, ErrorOp);
        Result =
            Builder.create<arith::AddIOp>(Loc, Result, TermValue).getResult();
      }
    }

    if (Form.Constant != 0 || !Result) {
      Value Constant = emitIntegerConstant(Loc, Form.Constant);
      if (!Result) {
        Result = Constant;
      } else {
        coerceBinaryOperands(Loc, Result, Constant, ErrorOp);
        Result = Builder.create<arith::AddIOp>(Loc, Result, Constant).getResult();
      }
    }

    LinearValueCache.emplace(std::move(Key), Result);
    LinearValueForms[Result] = Form;
    return Result;
  }

  Value emitAffineExprFallback(Location Loc, AffineExpr Expr,
                               ValueRange MapOperands, unsigned NumDims,
                               Operation &ErrorOp) {
    if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
      return Builder.create<arith::ConstantIndexOp>(Loc, Constant.getValue())
          .getResult();

    if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
      if (Dim.getPosition() >= NumDims || Dim.getPosition() >= MapOperands.size())
        fail(ErrorOp, "tilelift lower affine dim out of range");
      return materializeOperand(MapOperands[Dim.getPosition()], ErrorOp);
    }

    if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
      unsigned OperandIndex = NumDims + Symbol.getPosition();
      if (OperandIndex >= MapOperands.size())
        fail(ErrorOp, "tilelift lower affine symbol out of range");
      return materializeOperand(MapOperands[OperandIndex], ErrorOp);
    }

    auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
    if (!Binary)
      fail(ErrorOp, "tilelift lower unsupported affine expression");

    Value LhsValue = emitAffineExprFallback(Loc, Binary.getLHS(), MapOperands,
                                            NumDims, ErrorOp);
    Value RhsValue = emitAffineExprFallback(Loc, Binary.getRHS(), MapOperands,
                                            NumDims, ErrorOp);

    coerceBinaryOperands(Loc, LhsValue, RhsValue, ErrorOp);

    switch (Expr.getKind()) {
    case AffineExprKind::Add:
      return Builder.create<arith::AddIOp>(Loc, LhsValue, RhsValue).getResult();
    case AffineExprKind::Mul:
      return Builder.create<arith::MulIOp>(Loc, LhsValue, RhsValue).getResult();
    case AffineExprKind::FloorDiv:
      return Builder.create<arith::DivSIOp>(Loc, LhsValue, RhsValue).getResult();
    case AffineExprKind::Mod:
      return Builder.create<arith::RemSIOp>(Loc, LhsValue, RhsValue).getResult();
    case AffineExprKind::CeilDiv:
      fail(ErrorOp, "tilelift lower does not support affine ceildiv yet");
    default:
      fail(ErrorOp, "tilelift lower unsupported affine binary op");
    }
  }

  LinearIndexForm positiveTerms(const LinearIndexForm &Form) {
    LinearIndexForm Result;
    for (const LinearIndexTerm &Term : Form.Terms) {
      if (Term.Coeff > 0)
        Result.Terms.push_back(Term);
    }
    Result.Constant = Form.Constant;
    return normalizeLinearForm(std::move(Result));
  }

  LinearIndexForm negativeTermsAsPositive(const LinearIndexForm &Form) {
    LinearIndexForm Result;
    for (const LinearIndexTerm &Term : Form.Terms) {
      if (Term.Coeff < 0)
        Result.Terms.push_back({Term.Val, -Term.Coeff, Term.Varying});
    }
    return normalizeLinearForm(std::move(Result));
  }

  Value emitAffineConstraintMask(Location Loc, AffineExpr Constraint, bool IsEq,
                                 ValueRange Operands, unsigned NumDims,
                                 Operation &ErrorOp) {
    std::optional<LinearIndexForm> Form =
        affineExprLinearForm(Constraint, Operands, NumDims, ErrorOp);
    if (!Form)
      return {};
    *Form = normalizeLinearForm(std::move(*Form));

    LinearIndexForm Lhs = negativeTermsAsPositive(*Form);
    LinearIndexForm Rhs = positiveTerms(*Form);
    arith::CmpIPredicate Predicate = arith::CmpIPredicate::sle;
    if (IsEq) {
      Predicate = arith::CmpIPredicate::eq;
    } else if (Rhs.Constant == -1) {
      Predicate = arith::CmpIPredicate::slt;
      Rhs.Constant = 0;
    }

    Value LhsValue = lowerLinearForm(Loc, std::move(Lhs), ErrorOp);
    Value RhsValue = lowerLinearForm(Loc, std::move(Rhs), ErrorOp);
    coerceBinaryOperands(Loc, LhsValue, RhsValue, ErrorOp);
    return Builder.create<arith::CmpIOp>(Loc, Predicate, LhsValue, RhsValue);
  }

  Value emitMask(Location Loc, IntegerSet Set, ValueRange Operands,
                 Operation &ErrorOp) {
    SmallVector<Value, 4> Inputs;
    SmallVector<int64_t, 4> Shape = currentThreadShape();
    Type MaskTy = RankedTensorType::get(Shape, Builder.getI1Type());
    for (Value Operand : Operands) {
      Value Materialized = materializeOperand(Operand, ErrorOp);
      Inputs.push_back(Materialized);
    }

    Value Mask;
    for (unsigned I = 0, E = Set.getNumConstraints(); I < E; ++I) {
      Value ConstraintMask = emitAffineConstraintMask(
          Loc, Set.getConstraint(I), Set.isEq(I), Inputs, Set.getNumDims(),
          ErrorOp);
      if (!ConstraintMask) {
        Value Constraint =
            emitAffineExprFallback(Loc, Set.getConstraint(I), Inputs,
                                   Set.getNumDims(), ErrorOp);
        Value Zero = Builder.create<arith::ConstantIndexOp>(Loc, 0);
        coerceBinaryOperands(Loc, Constraint, Zero, ErrorOp);

        arith::CmpIPredicate Predicate =
            Set.isEq(I) ? arith::CmpIPredicate::eq : arith::CmpIPredicate::sge;
        ConstraintMask =
            Builder.create<arith::CmpIOp>(Loc, Predicate, Constraint, Zero);
      }
      Mask = Mask ? Builder.create<arith::AndIOp>(Loc, Mask, ConstraintMask)
                  : ConstraintMask;
    }

    if (!Mask) {
      Value True = Builder.create<arith::ConstantIntOp>(Loc, 1, 1);
      Mask = coerceValueToType(Loc, True, MaskTy, ErrorOp);
    }
    Mask = coerceValueToType(Loc, Mask, MaskTy, ErrorOp);
    return Mask;
  }

  Value emitAffineExpr(Location Loc, AffineExpr Expr, ValueRange MapOperands,
                       unsigned NumDims, Operation &ErrorOp) {
    std::optional<LinearIndexForm> Form =
        affineExprLinearForm(Expr, MapOperands, NumDims, ErrorOp);
    if (Form)
      return lowerLinearForm(Loc, std::move(*Form), ErrorOp);
    return emitAffineExprFallback(Loc, Expr, MapOperands, NumDims, ErrorOp);
  }

  SmallVector<Value, 4> emitAffineIndices(Location Loc, AffineMap Map,
                                          ValueRange MapOperands,
                                          Operation &ErrorOp) {
    SmallVector<Value, 4> Indices;
    for (AffineExpr Expr : Map.getResults()) {
      Indices.push_back(
          emitAffineExpr(Loc, Expr, MapOperands, Map.getNumDims(), ErrorOp));
    }
    return Indices;
  }

  LinearIndexForm linearElementOffsetForm(ArrayRef<int64_t> OffsetShape,
                                          ArrayRef<Value> FullIndices,
                                          Operation &ErrorOp) {
    int64_t Stride = 1;
    LinearIndexForm Offset;
    for (int64_t Dim = OffsetShape.size() - 1; Dim >= 0; --Dim) {
      LinearIndexForm Term = linearFormForValue(FullIndices[Dim]);
      if (Stride != 1)
        Term = scaleLinearForm(std::move(Term), Stride);
      Offset = addLinearForms(std::move(Offset), std::move(Term));

      if (Dim == 0)
        continue;
      int64_t DimSizeConst = OffsetShape[Dim];
      if (!ShapedType::isDynamic(DimSizeConst) && DimSizeConst == 1)
        continue;
      if (ShapedType::isDynamic(DimSizeConst) && Dim != 0)
        fail(ErrorOp,
             "tilelift lower only supports static trailing memref dimensions "
             "for offsets");
      if (!ShapedType::isDynamic(DimSizeConst))
        Stride *= DimSizeConst;
    }
    return Offset;
  }

  Value emitLinearElementOffset(Location Loc, ArrayRef<int64_t> OffsetShape,
                                ArrayRef<Value> FullIndices,
                                Operation &ErrorOp) {
    if (FullIndices.empty())
      return Builder.create<arith::ConstantIndexOp>(Loc, 0).getResult();

    LinearIndexForm Offset =
        linearElementOffsetForm(OffsetShape, FullIndices, ErrorOp);
    return lowerLinearForm(Loc, std::move(Offset), ErrorOp);
  }

  void growRankOneLocalAllocaForAccess(tile::MakePtrOp LocalBase,
                                       SmallVectorImpl<int64_t> &OffsetShape,
                                       ArrayRef<Value> FullIndices,
                                       Operation &ErrorOp) {
    if (!LocalBase || !LocalBase->hasAttr("tile.alloca") ||
        LocalBase->hasAttr("tile.alloc_context_rank") ||
        OffsetShape.size() != 1 || FullIndices.size() != 1)
      return;

    auto ShapeAttr =
        LocalBase->getAttrOfType<DenseI64ArrayAttr>("tile.alloc_shape");
    std::optional<int64_t> CurrentFlatSize = staticFlatShape(ShapeAttr);
    if (!CurrentFlatSize) {
      if (!ShapeAttr || ShapeAttr.asArrayRef().size() != 1 ||
          !ShapedType::isDynamic(ShapeAttr.asArrayRef().front()))
        return;
      CurrentFlatSize = 0;
    }

    LinearIndexForm Offset =
        linearElementOffsetForm(OffsetShape, FullIndices, ErrorOp);
    std::optional<int64_t> Upper = constantUpperBoundForLinearForm(Offset);
    if (!Upper || *Upper < 0)
      return;

    int64_t RequiredFlatSize = *Upper + 1;
    if (RequiredFlatSize <= *CurrentFlatSize)
      return;

    OffsetShape[0] = RequiredFlatSize;
    LocalBase->setAttr("tile.alloc_shape",
                       Builder.getDenseI64ArrayAttr(OffsetShape));
  }

  Value emitElementOffset(Location Loc, Value MemRef, ArrayRef<Value> Indices,
                          Operation &ErrorOp) {
    auto MemRefTy = dyn_cast<MemRefType>(MemRef.getType());
    if (!MemRefTy)
      fail(ErrorOp, "tilelift lower requires memref base for memory access");

    Value Base = materializeOperand(MemRef, ErrorOp);
    auto LocalBase = Base.getDefiningOp<tile::MakePtrOp>();
    unsigned LocalContextRank = 0;
    SmallVector<int64_t, 4> OffsetShape(MemRefTy.getShape().begin(),
                                        MemRefTy.getShape().end());
    if (LocalBase && LocalBase->hasAttr("tile.alloca")) {
      auto ShapeAttr =
          LocalBase->getAttrOfType<DenseI64ArrayAttr>("tile.alloc_shape");
      if (!ShapeAttr)
        fail(ErrorOp, "tilelift lower local alloca missing logical shape");
      OffsetShape.assign(ShapeAttr.asArrayRef().begin(),
                         ShapeAttr.asArrayRef().end());
      if (auto Attr =
              LocalBase->getAttrOfType<IntegerAttr>("tile.alloc_context_rank")) {
        LocalContextRank = Attr.getInt();
        if (!ShapeAttr)
          fail(ErrorOp, "tilelift lower local alloca missing logical shape");
      }
    }

    SmallVector<Value, 4> FullIndices;
    FullIndices.reserve(LocalContextRank + Indices.size());
    if (LocalContextRank) {
      if (ContextStack.empty() ||
          ContextStack.back().Coordinates.size() < LocalContextRank)
        fail(ErrorOp,
             "tilelift lower local alloca access escaped its thread context");
      for (unsigned I = 0; I < LocalContextRank; ++I)
        FullIndices.push_back(ContextStack.back().Coordinates[I]);
    }
    for (Value Index : Indices)
      FullIndices.push_back(materializeOperand(Index, ErrorOp));
    if (static_cast<int64_t>(FullIndices.size()) <
        static_cast<int64_t>(OffsetShape.size())) {
      int64_t OriginalRank = FullIndices.size();
      for (int64_t Dim = OriginalRank;
           Dim < static_cast<int64_t>(OffsetShape.size()); ++Dim) {
        if (OffsetShape[Dim] != 1)
          break;
        FullIndices.push_back(Builder.create<arith::ConstantIndexOp>(Loc, 0));
      }
    }

    if (static_cast<int64_t>(OffsetShape.size()) !=
        static_cast<int64_t>(FullIndices.size()))
      fail(ErrorOp, "tilelift lower memory access rank mismatch");

    growRankOneLocalAllocaForAccess(LocalBase, OffsetShape, FullIndices,
                                    ErrorOp);
    return emitLinearElementOffset(Loc, OffsetShape, FullIndices, ErrorOp);
  }

  Value emitLocalContextBasePointer(Location Loc, Value Base,
                                    Operation &ErrorOp) {
    auto LocalBase = Base.getDefiningOp<tile::MakePtrOp>();
    if (!LocalBase)
      return Base;

    auto ContextRankAttr =
        LocalBase->getAttrOfType<IntegerAttr>("tile.alloc_context_rank");
    if (!ContextRankAttr)
      return Base;

    unsigned LocalContextRank = ContextRankAttr.getInt();
    auto ShapeAttr =
        LocalBase->getAttrOfType<DenseI64ArrayAttr>("tile.alloc_shape");
    if (!ShapeAttr)
      fail(ErrorOp, "tilelift lower local alloca missing logical shape");
    if (ContextStack.empty() ||
        ContextStack.back().Coordinates.size() < LocalContextRank)
      fail(ErrorOp,
           "tilelift lower local alloca pointer escaped its thread context");

    SmallVector<int64_t, 4> OffsetShape(ShapeAttr.asArrayRef().begin(),
                                        ShapeAttr.asArrayRef().end());
    SmallVector<Value, 4> FullIndices;
    FullIndices.reserve(OffsetShape.size());
    for (unsigned I = 0; I < LocalContextRank; ++I)
      FullIndices.push_back(ContextStack.back().Coordinates[I]);
    while (FullIndices.size() < OffsetShape.size())
      FullIndices.push_back(Builder.create<arith::ConstantIndexOp>(Loc, 0));

    Value Offset = emitLinearElementOffset(Loc, OffsetShape, FullIndices,
                                           ErrorOp);
    Type ElementTy = tilePointerPointeeType(Base.getType());
    Type PtrTy =
        tilePointerTypeForAddPtr(Base.getType(), Offset.getType(), ElementTy,
                                 ErrorOp);
    return Builder.create<tile::AddPtrOp>(Loc, PtrTy, Base, Offset)
        .getResult();
  }

  Value emitTilePointer(Location Loc, Value MemRef, AffineMap Map,
                        ValueRange MapOperands, Type ElementTy,
                        Operation &ErrorOp) {
    SmallVector<Value, 4> Indices =
        emitAffineIndices(Loc, Map, MapOperands, ErrorOp);
    return emitTilePointer(Loc, MemRef, Indices, ElementTy, ErrorOp);
  }

  Value emitTilePointer(Location Loc, Value MemRef, ValueRange Indices,
                        Type ElementTy, Operation &ErrorOp) {
    SmallVector<Value, 4> IndexValues(Indices.begin(), Indices.end());
    Value Offset = emitElementOffset(Loc, MemRef, IndexValues, ErrorOp);

    Value Base = materializeOperand(MemRef, ErrorOp);
    if (!tilePointerPointeeType(Base.getType()))
      fail(ErrorOp, "tilelift lower requires memref base to map to tt.ptr");

    Type PtrTy =
        tilePointerTypeForAddPtr(Base.getType(), Offset.getType(), ElementTy,
                                 ErrorOp);
    return Builder.create<tile::AddPtrOp>(Loc, PtrTy, Base, Offset).getResult();
  }

  Type tilePointerTypeForOffset(Type OffsetTy, Type ElementTy,
                                Operation &ErrorOp) {
    Type PtrTy = tile::PointerType::get(Func.getContext(), ElementTy);
    if (auto OffsetTensor = dyn_cast<RankedTensorType>(OffsetTy))
      return RankedTensorType::get(OffsetTensor.getShape(), PtrTy);
    if (OffsetTy.isIndex() || isa<IntegerType>(OffsetTy))
      return PtrTy;
    fail(ErrorOp, "tilelift lower requires integer/index offset");
  }

  Type tilePointerTypeForAddPtr(Type BaseTy, Type OffsetTy, Type ElementTy,
                                Operation &ErrorOp) {
    if (isa<RankedTensorType>(BaseTy))
      return BaseTy;
    return tilePointerTypeForOffset(OffsetTy, ElementTy, ErrorOp);
  }

  Type tileValueTypeForPointer(Type PtrTy, Type ElementTy, Operation &ErrorOp) {
    if (auto Tensor = dyn_cast<RankedTensorType>(PtrTy))
      return RankedTensorType::get(Tensor.getShape(), ElementTy);
    if (isa<tile::PointerType>(PtrTy))
      return ElementTy;
    fail(ErrorOp, "tilelift lower requires tile pointer type");
  }

  Type tilePointerPointeeType(Type PtrTy) {
    if (auto Ptr = dyn_cast<tile::PointerType>(PtrTy))
      return Ptr.getPointeeType();
    if (auto Tensor = dyn_cast<RankedTensorType>(PtrTy))
      if (auto Ptr = dyn_cast<tile::PointerType>(Tensor.getElementType()))
        return Ptr.getPointeeType();
    return Type();
  }

  bool isI8(Type Ty) {
    auto IntTy = dyn_cast<IntegerType>(Ty);
    return IntTy && IntTy.getWidth() == 8;
  }

  std::optional<uint64_t> scalarByteWidth(Type Ty) {
    if (auto IntTy = dyn_cast<IntegerType>(Ty))
      return llvm::divideCeil(IntTy.getWidth(), 8);
    if (auto FloatTy = dyn_cast<FloatType>(Ty))
      return llvm::divideCeil(FloatTy.getWidth(), 8);
    return std::nullopt;
  }

  Value divideOffset(Location Loc, Value Offset, uint64_t Divisor,
                     Operation &ErrorOp) {
    if (Divisor == 1)
      return Offset;
    if (Offset.getType().isIndex()) {
      AffineExpr Expr = Builder.getAffineDimExpr(0).floorDiv(Divisor);
      AffineMap Map = AffineMap::get(/*dimCount=*/1, /*symbolCount=*/0, Expr);
      return Builder.create<affine::AffineApplyOp>(Loc, Map, Offset)
          .getResult();
    }
    if (auto TensorTy = dyn_cast<RankedTensorType>(Offset.getType())) {
      if (!isa<IntegerType>(TensorTy.getElementType()))
        fail(ErrorOp, "tilelift lower requires integer byte offset");
      auto Const = Builder.create<arith::ConstantOp>(
          Loc, Builder.getIntegerAttr(TensorTy.getElementType(), Divisor));
      Value Splat =
          Builder.create<tile::SplatOp>(Loc, TensorTy, Const).getResult();
      return Builder.create<arith::DivSIOp>(Loc, Offset, Splat).getResult();
    }
    if (!isa<IntegerType>(Offset.getType()))
      fail(ErrorOp, "tilelift lower requires integer byte offset");

    auto Const = Builder.create<arith::ConstantOp>(
        Loc, Builder.getIntegerAttr(Offset.getType(), Divisor));
    return Builder.create<arith::DivSIOp>(Loc, Offset, Const).getResult();
  }

  Value emitDomainCoordinate(Location Loc, Type ElementTy,
                             ArrayRef<std::pair<int64_t, int64_t>> Bounds,
                             unsigned Axis, Operation &ErrorOp) {
    if (Axis >= Bounds.size())
      fail(ErrorOp, "tilelift lower domain axis out of bounds");

    auto [Lower, Upper] = Bounds[Axis];
    if (Upper <= Lower)
      fail(ErrorOp, "tilelift lower requires positive affine.parallel bounds");

    Type RangeTy = RankedTensorType::get({Upper - Lower}, ElementTy);
    Value Range = Builder.create<tile::MakeRangeOp>(
        Loc, RangeTy, Builder.getI32IntegerAttr(Lower),
        Builder.getI32IntegerAttr(Upper));

    if (Bounds.size() == 1)
      return Range;

    SmallVector<int64_t, 4> Shape;
    Shape.reserve(Bounds.size());
    for (auto [DimLower, DimUpper] : Bounds) {
      if (DimUpper <= DimLower)
        fail(ErrorOp, "tilelift lower requires positive affine.parallel bounds");
      Shape.push_back(DimUpper - DimLower);
    }

    SmallVector<int64_t, 4> CurrentShape{Upper - Lower};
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

  SmallVector<int64_t, 4> currentThreadShape() const {
    SmallVector<int64_t, 4> Shape;
    if (ContextStack.empty())
      return Shape;
    for (auto [Lower, Upper] : ContextStack.back().Bounds)
      Shape.push_back(Upper - Lower);
    return Shape;
  }

  void bindValue(Value Old, Value New) { ValueMap[Old] = New; }

  void eraseRoots() {
    SmallVector<Operation *, 4> TopLevelRoots;
    for (Operation *Root : EraseRoots) {
      bool HasErasedParent = false;
      for (Operation *Parent = Root->getParentOp(); Parent;
           Parent = Parent->getParentOp()) {
        if (EraseRootSet.contains(Parent)) {
          HasErasedParent = true;
          break;
        }
      }
      if (!HasErasedParent)
        TopLevelRoots.push_back(Root);
    }

    for (Operation *Root : llvm::reverse(TopLevelRoots))
      Root->erase();
  }

  Type tilePointerTypeForArgument(Type Ty) {
    auto MemRefTy = dyn_cast<MemRefType>(Ty);
    if (!MemRefTy)
      return {};
    return tile::PointerType::get(Func.getContext(), MemRefTy.getElementType());
  }

  void rewriteFunctionArgumentPointers() {
    if (ArgumentPointers.empty())
      return;

    FunctionType OldType = Func.getFunctionType();
    SmallVector<Type, 8> Inputs(OldType.getInputs().begin(),
                                OldType.getInputs().end());
    SmallVector<std::pair<unsigned, tile::MakePtrOp>, 4> RewrittenPointers;
    Block &Entry = Func.getBody().front();
    for (auto [Index, Ptr] : ArgumentPointers) {
      BlockArgument Arg = Entry.getArgument(Index);
      if (!Arg.use_empty())
        continue;
      Inputs[Index] = Ptr.getType();
      RewrittenPointers.push_back({Index, Ptr});
    }
    if (RewrittenPointers.empty())
      return;

    Func.setFunctionType(
        FunctionType::get(Func.getContext(), Inputs, OldType.getResults()));

    for (auto [Index, Ptr] : RewrittenPointers) {
      BlockArgument Arg = Entry.getArgument(Index);
      Arg.setType(Ptr.getType());
      Ptr.getResult().replaceAllUsesWith(Arg);
      Ptr.erase();
    }

    ModuleOp Module = Func->getParentOfType<ModuleOp>();
    if (!Module)
      return;

    StringRef FuncName = Func.getName();
    Module.walk([&](func::CallOp Call) {
      if (Call.getCallee() != FuncName)
        return;

      OpBuilder Builder(Call);
      for (auto [Index, Ptr] : RewrittenPointers) {
        Value Operand = Call.getOperand(Index);
        Type PtrTy = tilePointerTypeForArgument(Operand.getType());
        if (!PtrTy)
          fail(*Call, "tilelift lower expected memref call operand for lifted "
                      "block pointer argument");
        auto CallPtr = Builder.create<tile::MakePtrOp>(Call.getLoc(), PtrTy);
        copyPointerIdentity(Operand, CallPtr);
        Call->setOperand(Index, CallPtr);
      }
    });
  }

  void setFreshPointerIdentity(tile::MakePtrOp Ptr) {
    Ptr->setAttr("tile.ptr_id",
                 Builder.getI64IntegerAttr(NextPointerIdentity++));
  }

  void markLocalAllocaPointer(tile::MakePtrOp Ptr, MemRefType MemRefTy) {
    SmallVector<int64_t, 4> LogicalShape = currentThreadShape();
    unsigned ContextRank = LogicalShape.size();
    llvm::append_range(LogicalShape, MemRefTy.getShape());
    Ptr->setAttr("tile.alloca", Builder.getUnitAttr());
    Ptr->setAttr("tile.alloc_shape",
                 Builder.getDenseI64ArrayAttr(LogicalShape));
    if (ContextRank)
      Ptr->setAttr("tile.alloc_context_rank",
                   Builder.getI64IntegerAttr(ContextRank));
    setFreshPointerIdentity(Ptr);
  }

  void copyPointerIdentity(Value Source, tile::MakePtrOp Ptr) {
    if (auto SourcePtr = Source.getDefiningOp<tile::MakePtrOp>()) {
      bool Copied = false;
      for (StringRef Name : {"tile.source_arg", "tile.ptr_id"}) {
        if (Attribute Attr = SourcePtr->getAttr(Name)) {
          Ptr->setAttr(Name, Attr);
          Copied = true;
        }
      }
      if (Copied)
        return;
    }
    if (auto Arg = dyn_cast<BlockArgument>(Source)) {
      Ptr->setAttr("tile.source_arg",
                   Builder.getI32IntegerAttr(Arg.getArgNumber()));
      return;
    }
    setFreshPointerIdentity(Ptr);
  }

  func::FuncOp Func;
  OpBuilder Builder;
  int64_t DynamicThreadUpper;
  DenseMap<Value, Value> ValueMap;
  DenseMap<Value, LinearIndexForm> LinearValueForms;
  std::map<std::string, Value> LinearValueCache;
  SmallVector<ThreadContext, 4> ContextStack;
  std::optional<Value> CurrentMask;
  bool ForceCloneScalarOps = false;
  SmallVector<Operation *, 8> EraseRoots;
  SmallPtrSet<Operation *, 8> EraseRootSet;
  SmallVector<std::pair<unsigned, tile::MakePtrOp>, 4> ArgumentPointers;
  int64_t NextPointerIdentity = 0;
};

class TileLiftLowerToTileIRPass
    : public PassWrapper<TileLiftLowerToTileIRPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftLowerToTileIRPass)

  TileLiftLowerToTileIRPass() = default;
  explicit TileLiftLowerToTileIRPass(int64_t DynamicThreadBound)
      : DynamicThreadBound(DynamicThreadBound) {}

  StringRef getArgument() const final { return "tilelift-lower-to-tile-ir"; }

  StringRef getDescription() const final {
    return "Lower IR to TileLift tile IR.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, arith::ArithDialect,
                    func::FuncDialect, math::MathDialect, memref::MemRefDialect,
                    scf::SCFDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    bool HasExtractedBlock = llvm::any_of(
        getOperation().getOps<func::FuncOp>(), [](func::FuncOp Func) {
          return Func->hasAttr("tile.extracted_block");
        });

    for (func::FuncOp Func : getOperation().getOps<func::FuncOp>()) {
      if (Func.isDeclaration())
        continue;
      if (HasExtractedBlock && !Func->hasAttr("tile.extracted_block"))
        continue;
      if (failed(TileLowerer(Func, DynamicThreadBound).run())) {
        signalPassFailure();
        return;
      }
    }
  }

private:
  int64_t DynamicThreadBound = kCudaMaxThreadsPerBlock;
};

} // namespace

std::unique_ptr<Pass> createTileLiftLowerToTileIRPass(
    int64_t DynamicThreadBound) {
  return std::make_unique<TileLiftLowerToTileIRPass>(DynamicThreadBound);
}

} // namespace tile_lift
