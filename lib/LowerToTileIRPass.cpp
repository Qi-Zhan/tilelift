#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <optional>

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
};

static bool isTileScalarType(Type Ty) { return !isa<ShapedType>(Ty); }

static std::optional<ArrayRef<int64_t>> rankedShape(Type Ty) {
  if (auto Tensor = dyn_cast<RankedTensorType>(Ty))
    return Tensor.getShape();
  return std::nullopt;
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

static std::string integerSetText(IntegerSet Set) {
  std::string Text;
  llvm::raw_string_ostream OS(Text);
  Set.print(OS);
  return Text;
}

class TileLowerer {
public:
  explicit TileLowerer(func::FuncOp Func) : Func(Func), Builder(Func) {}

  LogicalResult run() {
    initializeArguments();
    if (failed(executeRegion(Func.getBody())))
      return failure();
    eraseRoots();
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
      if (failed(executeOperation(Op)))
        return failure();
    }
    return success();
  }

  LogicalResult executeOperation(Operation &Op) {
    return llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
        .Case<affine::AffineParallelOp>(
            [&](auto Parallel) { return executeAffineParallel(Parallel); })
        .Case<affine::AffineForOp>(
            [&](auto For) { return executeUnsupported(For); })
        .Case<affine::AffineIfOp>(
            [&](auto If) { return executeAffineIf(If); })
        .Case<affine::AffineApplyOp>(
            [&](auto Apply) { return executeUnsupported(Apply); })
        .Case<scf::ForOp>([&](auto For) { return executeUnsupported(For); })
        .Case<scf::IfOp>([&](auto If) { return executeUnsupported(If); })
        .Case<scf::ParallelOp>(
            [&](auto Parallel) { return executeUnsupported(Parallel); })
        .Case<scf::WhileOp>(
            [&](auto While) { return executeUnsupported(While); })
        .Default([&](Operation *Leaf) { return executeLeaf(*Leaf); });
  }

  LogicalResult executeAffineParallel(affine::AffineParallelOp Parallel) {
    FailureOr<SmallVector<std::pair<int64_t, int64_t>, 4>> Bounds =
        constantParallelBounds(Parallel);
    if (failed(Bounds))
      return Parallel.emitError(
          "tilelift lower currently requires constant affine.parallel bounds");

    Builder.setInsertionPoint(Parallel);

    ThreadContext Context;
    Context.Scope = Parallel.getOperation();
    Context.Bounds = std::move(*Bounds);

    for (auto It : llvm::enumerate(Parallel.getIVs())) {
      BlockArgument IV = It.value();
      FailureOr<Value> Coordinate = emitDomainCoordinate(
          Parallel.getLoc(), IV.getType(), Context.Bounds, It.index(), *Parallel);
      if (failed(Coordinate))
        return failure();
      bindValue(IV, *Coordinate);
      Context.IVs.push_back(IV);
      Context.Coordinates.push_back(*Coordinate);
    }
    Context.LaneIndex = Context.Coordinates.back();

    ContextStack.push_back(std::move(Context));
    if (failed(executeRegion(Parallel.getRegion())))
      return failure();
    for (Value IV : ContextStack.back().IVs)
      ValueMap.erase(IV);
    ContextStack.pop_back();

    EraseRoots.push_back(Parallel.getOperation());
    EraseRootSet.insert(Parallel.getOperation());
    return success();
  }

  LogicalResult executeAffineIf(affine::AffineIfOp If) {
    if (ContextStack.empty())
      return If.emitError("tilelift lower requires affine.if in a thread "
                          "context");
    if (If.hasElse())
      return If.emitError("tilelift lower does not support affine.if with else "
                          "yet");

    FailureOr<Value> Mask = emitMask(If.getLoc(), If.getIntegerSet(),
                                     If.getOperands(), *If);
    if (failed(Mask))
      return failure();

    std::optional<Value> SavedMask = CurrentMask;
    if (SavedMask) {
      CurrentMask =
          Builder.create<arith::AndIOp>(If.getLoc(), *SavedMask, *Mask);
    } else {
      CurrentMask = *Mask;
    }

    if (failed(executeRegion(If.getThenRegion())))
      return failure();
    CurrentMask = SavedMask;

    EraseRoots.push_back(If.getOperation());
    EraseRootSet.insert(If.getOperation());
    return success();
  }

  LogicalResult executeUnsupported(Operation *Op) {
    Op->emitError("tilelift lower has a dispatch case for this op, but the "
                  "handler is not implemented yet");
    return failure();
  }

  LogicalResult executeLeaf(Operation &Op) {
    return llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
        .Case<arith::ConstantOp>([&](auto Constant) {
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
            [&](auto Load) { return executeUnsupported(Load); })
        .Case<memref::StoreOp>(
            [&](auto Store) { return executeUnsupported(Store); })
        .Case<affine::AffineLoadOp>(
            [&](auto Load) { return executeAffineLoad(Load); })
        .Case<affine::AffineStoreOp>(
            [&](auto Store) { return executeAffineStore(Store); })
        .Case<memref::AllocaOp>(
            [&](auto Alloc) { return executeUnsupported(Alloc); })
        .Case<memref::CastOp>(
            [&](auto Cast) { return executeUnsupported(Cast); })
        .Case<func::CallOp>(
            [&](auto Call) { return executeUnsupported(Call); })
        .Default([&](Operation *Leaf) {
          if (isa<tile::TileDialect>(Leaf->getDialect()))
            return success();
          if (ContextStack.empty())
            return success();
          return executePointwise(*Leaf);
        });
  }

  LogicalResult bindResultsToSelf(Operation &Op) {
    for (Value Result : Op.getResults())
      bindValue(Result, Result);
    return success();
  }

  LogicalResult executeAffineLoad(affine::AffineLoadOp Load) {
    if (ContextStack.empty())
      return Load.emitError("tilelift lower requires affine.load in a thread "
                            "context");
    if (CurrentMask)
      return Load.emitError(
          "tilelift lower does not support masked affine.load yet");

    FailureOr<Value> Ptr =
        emitTilePointer(Load.getLoc(), Load.getMemref(), Load.getMap(),
                        Load.getIndices(), Load.getType(), *Load);
    if (failed(Ptr))
      return failure();

    FailureOr<Type> ResultTy =
        tileValueTypeForPointer((*Ptr).getType(), Load.getType(), *Load);
    if (failed(ResultTy))
      return failure();

    auto TileLoad = Builder.create<tile::LoadOp>(
        Load.getLoc(), *ResultTy, *Ptr, Value(), Value(),
        tile::CacheModifier::NONE, tile::EvictionPolicy::NORMAL, false);
    bindValue(Load.getResult(), TileLoad.getResult());
    return success();
  }

  LogicalResult executeAffineStore(affine::AffineStoreOp Store) {
    if (ContextStack.empty())
      return Store.emitError("tilelift lower requires affine.store in a thread "
                             "context");

    FailureOr<Value> Ptr =
        emitTilePointer(Store.getLoc(), Store.getMemref(), Store.getMap(),
                        Store.getIndices(),
                        Store.getMemRefType().getElementType(), *Store);
    if (failed(Ptr))
      return failure();

    FailureOr<Value> Stored = materializeOperand(Store.getValue(), *Store);
    if (failed(Stored))
      return failure();

    FailureOr<Type> ExpectedTy = tileValueTypeForPointer(
        (*Ptr).getType(), Store.getMemRefType().getElementType(), *Store);
    if (failed(ExpectedTy))
      return failure();
    FailureOr<Value> Coerced =
        coerceValueToType(Store.getLoc(), *Stored, *ExpectedTy, *Store);
    if (failed(Coerced))
      return failure();

    Builder.create<tile::StoreOp>(Store.getLoc(), *Ptr, *Coerced,
                                  CurrentMask.value_or(Value()),
                                  tile::CacheModifier::NONE,
                                  tile::EvictionPolicy::NORMAL);
    return success();
  }

  LogicalResult executePointwise(Operation &Op) {
    LogicalResult Supported = llvm::TypeSwitch<Operation *, LogicalResult>(&Op)
        .Case<arith::ConstantOp, arith::IndexCastOp, arith::ExtFOp,
              arith::TruncFOp, arith::ExtSIOp, arith::ExtUIOp,
              arith::TruncIOp, arith::SIToFPOp, arith::FPToSIOp,
              arith::FPToUIOp, arith::BitcastOp, arith::AddIOp,
              arith::AddFOp, arith::SubIOp, arith::SubFOp,
              arith::MulIOp, arith::MulFOp, arith::MaximumFOp,
              arith::MinimumFOp, arith::DivSIOp, arith::DivUIOp,
              arith::DivFOp, arith::RemSIOp, arith::RemUIOp,
              arith::XOrIOp, arith::AndIOp, arith::OrIOp, arith::ShLIOp,
              arith::ShRSIOp, arith::ShRUIOp, arith::NegFOp,
              arith::CmpIOp, arith::CmpFOp, arith::SelectOp, math::PowFOp,
              math::AbsFOp, math::ExpOp, math::SqrtOp, math::LogOp,
              math::SinOp, math::CosOp, math::RoundEvenOp>([](auto) {
              return success();
            })
        .Default([&](Operation *Unsupported) {
          Unsupported->emitError(
              "tilelift lower does not handle this op in thread context yet");
          return failure();
        });
    if (failed(Supported))
      return failure();

    if (ContextStack.empty())
      Builder.setInsertionPoint(&Op);

    SmallVector<Value, 4> Operands;
    Operands.reserve(Op.getNumOperands());
    std::optional<SmallVector<int64_t, 4>> TargetShape;

    for (Value Operand : Op.getOperands()) {
      FailureOr<Value> Materialized = materializeOperand(Operand, Op);
      if (failed(Materialized))
        return failure();
      if (std::optional<ArrayRef<int64_t>> Shape =
              rankedShape((*Materialized).getType())) {
        if (!TargetShape)
          TargetShape = SmallVector<int64_t, 4>(Shape->begin(), Shape->end());
        else if (!llvm::equal(*TargetShape, *Shape))
          return Op.emitError("tilelift lower found mismatched tile shapes");
      }
      Operands.push_back(*Materialized);
    }

    if (TargetShape) {
      for (Value &Operand : Operands) {
        FailureOr<Value> Coerced =
            coerceToShape(Op.getLoc(), Operand, *TargetShape, Op);
        if (failed(Coerced))
          return failure();
        Operand = *Coerced;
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
    return success();
  }

  FailureOr<Value> materializeOperand(Value Old, Operation &ErrorOp) {
    auto It = ValueMap.find(Old);
    if (It != ValueMap.end())
      return It->second;

    if (!isDefinedInCurrentThreadContext(Old))
      return Old;

    return ErrorOp.emitError("tilelift lower missing lifted value for operand");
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

  FailureOr<Value> coerceToShape(Location Loc, Value Input,
                                 ArrayRef<int64_t> Shape,
                                 Operation &ErrorOp) {
    if (auto TensorTy = dyn_cast<RankedTensorType>(Input.getType())) {
      if (llvm::equal(TensorTy.getShape(), Shape))
        return Input;
      return ErrorOp.emitError("tilelift lower cannot reshape tile operand yet");
    }

    if (isa<ShapedType>(Input.getType()))
      return ErrorOp.emitError("tilelift lower can only splat scalar values");

    Type ResultTy = RankedTensorType::get(Shape, Input.getType());
    return Builder.create<tile::SplatOp>(Loc, ResultTy, Input).getResult();
  }

  FailureOr<Value> coerceValueToType(Location Loc, Value Input, Type TargetTy,
                                     Operation &ErrorOp) {
    if (Input.getType() == TargetTy)
      return Input;
    if (auto TargetTensor = dyn_cast<RankedTensorType>(TargetTy))
      return coerceToShape(Loc, Input, TargetTensor.getShape(), ErrorOp);
    return ErrorOp.emitError("tilelift lower cannot coerce value to target "
                             "type");
  }

  LogicalResult coerceBinaryOperands(Location Loc, Value &Lhs, Value &Rhs,
                                     Operation &ErrorOp) {
    std::optional<ArrayRef<int64_t>> LhsShape = rankedShape(Lhs.getType());
    std::optional<ArrayRef<int64_t>> RhsShape = rankedShape(Rhs.getType());
    if (!LhsShape && !RhsShape)
      return success();
    if (LhsShape && RhsShape) {
      if (llvm::equal(*LhsShape, *RhsShape))
        return success();
      return ErrorOp.emitError("tilelift lower found mismatched tile shapes");
    }

    ArrayRef<int64_t> Shape = LhsShape ? *LhsShape : *RhsShape;
    if (!LhsShape) {
      FailureOr<Value> Coerced = coerceToShape(Loc, Lhs, Shape, ErrorOp);
      if (failed(Coerced))
        return failure();
      Lhs = *Coerced;
    }
    if (!RhsShape) {
      FailureOr<Value> Coerced = coerceToShape(Loc, Rhs, Shape, ErrorOp);
      if (failed(Coerced))
        return failure();
      Rhs = *Coerced;
    }
    return success();
  }

  FailureOr<Value> emitMask(Location Loc, IntegerSet Set, ValueRange Operands,
                            Operation &ErrorOp) {
    SmallVector<Value, 4> Inputs;
    SmallVector<int64_t, 4> Shape = currentThreadShape();
    Type MaskTy = RankedTensorType::get(Shape, Builder.getI1Type());
    Type IndexTensorTy = RankedTensorType::get(Shape, Builder.getIndexType());
    for (Value Operand : Operands) {
      FailureOr<Value> Materialized = materializeOperand(Operand, ErrorOp);
      if (failed(Materialized))
        return failure();
      FailureOr<Value> Coerced =
          coerceValueToType(Loc, *Materialized, IndexTensorTy, ErrorOp);
      if (failed(Coerced))
        return failure();
      Inputs.push_back(*Coerced);
    }
    return Builder
        .create<tile::MaskOp>(Loc, MaskTy, Builder.getStringAttr(integerSetText(Set)),
                              Inputs)
        .getResult();
  }

  FailureOr<Value> emitAffineExpr(Location Loc, AffineExpr Expr,
                                  ValueRange MapOperands, unsigned NumDims,
                                  Operation &ErrorOp) {
    if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
      return Builder.create<arith::ConstantIndexOp>(Loc, Constant.getValue())
          .getResult();

    if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
      if (Dim.getPosition() >= NumDims || Dim.getPosition() >= MapOperands.size())
        return ErrorOp.emitError("tilelift lower affine dim out of range");
      return materializeOperand(MapOperands[Dim.getPosition()], ErrorOp);
    }

    if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
      unsigned OperandIndex = NumDims + Symbol.getPosition();
      if (OperandIndex >= MapOperands.size())
        return ErrorOp.emitError("tilelift lower affine symbol out of range");
      return materializeOperand(MapOperands[OperandIndex], ErrorOp);
    }

    auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
    if (!Binary)
      return ErrorOp.emitError("tilelift lower unsupported affine expression");

    FailureOr<Value> Lhs =
        emitAffineExpr(Loc, Binary.getLHS(), MapOperands, NumDims, ErrorOp);
    if (failed(Lhs))
      return failure();
    FailureOr<Value> Rhs =
        emitAffineExpr(Loc, Binary.getRHS(), MapOperands, NumDims, ErrorOp);
    if (failed(Rhs))
      return failure();

    Value LhsValue = *Lhs;
    Value RhsValue = *Rhs;
    if (failed(coerceBinaryOperands(Loc, LhsValue, RhsValue, ErrorOp)))
      return failure();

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
      return ErrorOp.emitError("tilelift lower does not support affine ceildiv "
                               "yet");
    default:
      return ErrorOp.emitError("tilelift lower unsupported affine binary op");
    }
  }

  FailureOr<SmallVector<Value, 4>>
  emitAffineIndices(Location Loc, AffineMap Map, ValueRange MapOperands,
                    Operation &ErrorOp) {
    SmallVector<Value, 4> Indices;
    for (AffineExpr Expr : Map.getResults()) {
      FailureOr<Value> Index =
          emitAffineExpr(Loc, Expr, MapOperands, Map.getNumDims(), ErrorOp);
      if (failed(Index))
        return failure();
      Indices.push_back(*Index);
    }
    return Indices;
  }

  FailureOr<Value> emitElementOffset(Location Loc, Value MemRef,
                                     ArrayRef<Value> Indices,
                                     Operation &ErrorOp) {
    auto MemRefTy = dyn_cast<MemRefType>(MemRef.getType());
    if (!MemRefTy)
      return ErrorOp.emitError("tilelift lower requires memref base for memory "
                               "access");

    SmallVector<Value, 4> FullIndices(Indices.begin(), Indices.end());
    if (static_cast<int64_t>(FullIndices.size()) < MemRefTy.getRank()) {
      int64_t OriginalRank = FullIndices.size();
      for (int64_t Dim = OriginalRank; Dim < MemRefTy.getRank(); ++Dim) {
        if (MemRefTy.getDimSize(Dim) != 1)
          break;
        FullIndices.push_back(Builder.create<arith::ConstantIndexOp>(Loc, 0));
      }
    }

    if (MemRefTy.getRank() != static_cast<int64_t>(FullIndices.size()))
      return ErrorOp.emitError("tilelift lower memory access rank mismatch");

    if (FullIndices.empty())
      return Builder.create<arith::ConstantIndexOp>(Loc, 0).getResult();

    int64_t Stride = 1;
    Value Offset;
    for (int64_t Dim = MemRefTy.getRank() - 1; Dim >= 0; --Dim) {
      Value Term = FullIndices[Dim];
      if (Stride != 1) {
        Value StrideValue =
            Builder.create<arith::ConstantIndexOp>(Loc, Stride).getResult();
        if (failed(coerceBinaryOperands(Loc, Term, StrideValue, ErrorOp)))
          return failure();
        Term = Builder.create<arith::MulIOp>(Loc, Term, StrideValue).getResult();
      }

      if (!Offset) {
        Offset = Term;
      } else {
        if (failed(coerceBinaryOperands(Loc, Term, Offset, ErrorOp)))
          return failure();
        Offset = Builder.create<arith::AddIOp>(Loc, Term, Offset).getResult();
      }

      int64_t Size = MemRefTy.getDimSize(Dim);
      if (ShapedType::isDynamic(Size) && Dim != 0)
        return ErrorOp.emitError("tilelift lower only supports static trailing "
                                 "memref dimensions for offsets");
      if (!ShapedType::isDynamic(Size))
        Stride *= Size;
    }
    return Offset;
  }

  FailureOr<Value> emitTilePointer(Location Loc, Value MemRef, AffineMap Map,
                                   ValueRange MapOperands, Type ElementTy,
                                   Operation &ErrorOp) {
    FailureOr<SmallVector<Value, 4>> Indices =
        emitAffineIndices(Loc, Map, MapOperands, ErrorOp);
    if (failed(Indices))
      return failure();

    FailureOr<Value> Offset =
        emitElementOffset(Loc, MemRef, *Indices, ErrorOp);
    if (failed(Offset))
      return failure();

    FailureOr<Value> Base = materializeOperand(MemRef, ErrorOp);
    if (failed(Base))
      return failure();
    if (!isa<tile::PointerType>((*Base).getType()))
      return ErrorOp.emitError("tilelift lower requires memref base to map to "
                               "tt.ptr");

    FailureOr<Type> PtrTy =
        tilePointerTypeForOffset((*Offset).getType(), ElementTy, ErrorOp);
    if (failed(PtrTy))
      return failure();
    return Builder.create<tile::AddPtrOp>(Loc, *PtrTy, *Base, *Offset)
        .getResult();
  }

  FailureOr<Type> tilePointerTypeForOffset(Type OffsetTy, Type ElementTy,
                                           Operation &ErrorOp) {
    Type PtrTy = tile::PointerType::get(Func.getContext(), ElementTy);
    if (auto Tensor = dyn_cast<RankedTensorType>(OffsetTy))
      return RankedTensorType::get(Tensor.getShape(), PtrTy);
    if (OffsetTy.isIndex() || isa<IntegerType>(OffsetTy))
      return PtrTy;
    return ErrorOp.emitError("tilelift lower requires integer/index offset");
  }

  FailureOr<Type> tileValueTypeForPointer(Type PtrTy, Type ElementTy,
                                          Operation &ErrorOp) {
    if (auto Tensor = dyn_cast<RankedTensorType>(PtrTy))
      return RankedTensorType::get(Tensor.getShape(), ElementTy);
    if (isa<tile::PointerType>(PtrTy))
      return ElementTy;
    return ErrorOp.emitError("tilelift lower requires tile pointer type");
  }

  FailureOr<Value>
  emitDomainCoordinate(Location Loc, Type ElementTy,
                       ArrayRef<std::pair<int64_t, int64_t>> Bounds,
                       unsigned Axis, Operation &ErrorOp) {
    if (Axis >= Bounds.size())
      return ErrorOp.emitError("tilelift lower domain axis out of bounds");

    auto [Lower, Upper] = Bounds[Axis];
    if (Upper <= Lower)
      return ErrorOp.emitError(
          "tilelift lower requires positive affine.parallel bounds");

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
        return ErrorOp.emitError(
            "tilelift lower requires positive affine.parallel bounds");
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

  func::FuncOp Func;
  OpBuilder Builder;
  DenseMap<Value, Value> ValueMap;
  SmallVector<ThreadContext, 4> ContextStack;
  std::optional<Value> CurrentMask;
  SmallVector<Operation *, 8> EraseRoots;
  SmallPtrSet<Operation *, 8> EraseRootSet;
};

class TileLiftLowerToTileIRPass
    : public PassWrapper<TileLiftLowerToTileIRPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftLowerToTileIRPass)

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
    for (func::FuncOp Func : getOperation().getOps<func::FuncOp>()) {
      if (Func.isDeclaration())
        continue;
      if (failed(TileLowerer(Func).run())) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftLowerToTileIRPass() {
  return std::make_unique<TileLiftLowerToTileIRPass>();
}

} // namespace tile_lift
