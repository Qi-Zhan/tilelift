#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

static RankedTensorType rankedTensor(Type Ty) {
  return dyn_cast<RankedTensorType>(Ty);
}

static bool isI32AddReduce(tile::ReduceOp Reduce) {
  if (Reduce.getNumOperands() != 1 || Reduce.getNumResults() != 1)
    return false;
  auto SrcTy = rankedTensor(Reduce.getSrcs().front().getType());
  auto ResultTy = rankedTensor(Reduce.getResults().front().getType());
  if (!SrcTy || !ResultTy || !SrcTy.getElementType().isInteger(32) ||
      !ResultTy.getElementType().isInteger(32))
    return false;
  if (Reduce.getCombiner().empty())
    return false;

  Block &Body = Reduce.getCombiner().front();
  auto Return = dyn_cast<tile::ReduceReturnOp>(Body.getTerminator());
  if (!Return || Return.getNumOperands() != 1)
    return false;
  auto Add = Return.getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!Add)
    return false;
  return (Add.getLhs() == Body.getArgument(0) &&
          Add.getRhs() == Body.getArgument(1)) ||
         (Add.getLhs() == Body.getArgument(1) &&
          Add.getRhs() == Body.getArgument(0));
}

static void buildI32AddCombiner(OpBuilder &Builder, Location Loc,
                                Region &Combiner) {
  Block *Body = new Block();
  Body->addArgument(Builder.getI32Type(), Loc);
  Body->addArgument(Builder.getI32Type(), Loc);
  Combiner.push_back(Body);

  OpBuilder::InsertionGuard Guard(Builder);
  Builder.setInsertionPointToStart(Body);
  Value Sum = Builder.create<arith::AddIOp>(Loc, Body->getArgument(0),
                                            Body->getArgument(1));
  Builder.create<tile::ReduceReturnOp>(Loc, Sum);
}

static Value splat(OpBuilder &Builder, Location Loc, Value V,
                   ArrayRef<int64_t> Shape) {
  auto TensorTy = RankedTensorType::get(Shape, V.getType());
  return Builder.create<tile::SplatOp>(Loc, TensorTy, V).getResult();
}

static Value expand(OpBuilder &Builder, Location Loc, Value V,
                    ArrayRef<int64_t> Shape, unsigned Axis) {
  auto Tensor = rankedTensor(V.getType());
  if (!Tensor)
    return {};
  auto Ty = RankedTensorType::get(Shape, Tensor.getElementType());
  return Builder.create<tile::ExpandDimsOp>(Loc, Ty, V,
                                            Builder.getI32IntegerAttr(Axis));
}

static Value broadcast(OpBuilder &Builder, Location Loc, Value V,
                       ArrayRef<int64_t> Shape) {
  auto Tensor = rankedTensor(V.getType());
  if (!Tensor)
    return {};
  auto Ty = RankedTensorType::get(Shape, Tensor.getElementType());
  return Builder.create<tile::BroadcastOp>(Loc, Ty, V).getResult();
}

static bool replaceLaunchDivisor(func::FuncOp HostFunc, Value DivLhs,
                                 int64_t OldDivisor, int64_t NewDivisor) {
  bool Changed = false;
  HostFunc.walk([&](arith::DivSIOp Div) {
    if (Div.getLhs() != DivLhs)
      return;
    APInt Int;
    if (!matchPattern(Div.getRhs(), m_ConstantInt(&Int)) ||
        Int.getSExtValue() != OldDivisor)
      return;

    OpBuilder Builder(Div);
    Value NewConst = Builder.create<arith::ConstantOp>(
        Div.getLoc(), Builder.getI32IntegerAttr(NewDivisor));
    Div.getRhsMutable().assign(NewConst);
    Changed = true;
  });
  return Changed;
}

struct Schedule {
  int64_t G = 0;
  int64_t K = 0;
};

static std::optional<int64_t> chooseG(int64_t OldG) {
  for (int64_t Candidate : {64, 32, 16, 8}) {
    if (OldG >= Candidate && OldG % Candidate == 0)
      return Candidate;
  }
  return std::nullopt;
}

static std::optional<int64_t> chooseK(int64_t K) {
  if (K < 512)
    return std::nullopt;
  for (int64_t Candidate : {256, 128, 64}) {
    if (K >= Candidate && K % Candidate == 0)
      return Candidate;
  }
  return std::nullopt;
}

static std::optional<Schedule> chooseSchedule(int64_t OldG, int64_t K) {
  if (OldG <= 0 || K <= 0)
    return std::nullopt;
  auto NewG = chooseG(OldG);
  auto ChunkK = chooseK(K);
  if (!NewG || !ChunkK)
    return std::nullopt;
  if (*NewG == OldG && *ChunkK == K)
    return std::nullopt;
  return Schedule{*NewG, *ChunkK};
}

class ReductionScheduler {
public:
  explicit ReductionScheduler(ModuleOp Module) : Module(Module) {}

  bool run() {
    bool Changed = false;
    SmallVector<tile::ReduceOp, 8> Reduces;
    Module.walk([&](tile::ReduceOp Reduce) { Reduces.push_back(Reduce); });
    for (tile::ReduceOp Reduce : Reduces) {
      if (Reduce->getBlock())
        Changed |= trySchedule(Reduce);
    }
    return Changed;
  }

private:
  ModuleOp Module;

  bool trySchedule(tile::ReduceOp Reduce) {
    if (!isI32AddReduce(Reduce))
      return false;
    if (Reduce.getAxis() != 1)
      return false;

    auto Load = Reduce.getSrcs().front().getDefiningOp<tile::LoadOp>();
    if (!Load || Load.getMask() || Load.getOther())
      return false;
    auto InputPtr = Load.getPtr().getDefiningOp<tile::AddPtrOp>();
    if (!InputPtr)
      return false;

    auto SrcTy = rankedTensor(Load.getResult().getType());
    auto ResultTy = rankedTensor(Reduce.getResult().front().getType());
    if (!SrcTy || SrcTy.getRank() != 2 || !ResultTy ||
        ResultTy.getRank() != 1)
      return false;

    int64_t OldG = SrcTy.getDimSize(0);
    int64_t K = SrcTy.getDimSize(1);
    std::optional<Schedule> Schedule = chooseSchedule(OldG, K);
    if (!Schedule)
      return false;

    tile::StoreOp Store;
    for (Operation *User : Reduce.getResult().front().getUsers()) {
      auto Candidate = dyn_cast<tile::StoreOp>(User);
      if (!Candidate || Store)
        return false;
      Store = Candidate;
    }
    if (!Store || Store.getMask())
      return false;
    if (!Store.getPtr().getDefiningOp<tile::AddPtrOp>())
      return false;

    func::FuncOp BlockFunc = Reduce->getParentOfType<func::FuncOp>();
    if (!BlockFunc || !BlockFunc->hasAttr("tile.extracted_block") ||
        BlockFunc.getNumArguments() < 3)
      return false;

    if (!updateHostLaunch(BlockFunc, OldG, Schedule->G))
      return false;

    rewriteBlock(BlockFunc, Reduce, Load, InputPtr, Store, Schedule->G,
                 Schedule->K, K);
    return true;
  }

  bool updateHostLaunch(func::FuncOp BlockFunc, int64_t OldG, int64_t NewG) {
    auto SourceFunc =
        BlockFunc->getAttrOfType<FlatSymbolRefAttr>("tile.source_func");
    if (!SourceFunc)
      return false;
    func::FuncOp HostFunc =
        Module.lookupSymbol<func::FuncOp>(SourceFunc.getValue());
    if (!HostFunc)
      return false;

    func::CallOp LaunchCall;
    HostFunc.walk([&](func::CallOp Call) {
      if (Call.getCallee() == BlockFunc.getSymName())
        LaunchCall = Call;
    });
    if (!LaunchCall || LaunchCall.getNumOperands() < 3)
      return false;
    return replaceLaunchDivisor(HostFunc, LaunchCall.getOperand(2), OldG,
                                NewG);
  }

  void rewriteBlock(func::FuncOp BlockFunc, tile::ReduceOp Reduce,
                    tile::LoadOp Load, tile::AddPtrOp InputPtr,
                    tile::StoreOp Store, int64_t NewG, int64_t ChunkK,
                    int64_t K) {
    Block &Body = BlockFunc.getBody().front();
    SmallVector<Operation *, 32> OldOps;
    for (Operation &Op : Body.without_terminator())
      OldOps.push_back(&Op);

    OpBuilder Builder(&Body, Body.getTerminator()->getIterator());
    Location Loc = Reduce.getLoc();
    Type IndexTy = Builder.getIndexType();
    Type I32Ty = Builder.getI32Type();

    Value C0 = Builder.create<arith::ConstantIndexOp>(Loc, 0);
    Value C1 = Builder.create<arith::ConstantIndexOp>(Loc, 1);
    Value CK = Builder.create<arith::ConstantIndexOp>(Loc, K);
    Value CChunk = Builder.create<arith::ConstantIndexOp>(Loc, ChunkK);
    Value CNewG = Builder.create<arith::ConstantIndexOp>(Loc, NewG);
    Value CZeroI32 = Builder.create<arith::ConstantIntOp>(Loc, 0, 32);

    Value ProgramId = Builder.create<tile::GetProgramIdOp>(
        Loc, Builder.getI32Type(), tile::ProgramDim::X);
    Value ProgramIndex =
        Builder.create<arith::IndexCastOp>(Loc, IndexTy, ProgramId);
    Value BaseG = Builder.create<arith::MulIOp>(Loc, ProgramIndex, CNewG);

    auto GRangeTy = RankedTensorType::get({NewG}, IndexTy);
    Value GRange = Builder.create<tile::MakeRangeOp>(
        Loc, GRangeTy, Builder.getI32IntegerAttr(0),
        Builder.getI32IntegerAttr(NewG));
    Value Gids = Builder.create<arith::AddIOp>(
        Loc, GRange, splat(Builder, Loc, BaseG, {NewG}));

    Value AccInit = splat(Builder, Loc, CZeroI32, {NewG});

    auto For = Builder.create<affine::AffineForOp>(
        Loc, /*lowerBound=*/0, /*upperBound=*/K, /*step=*/ChunkK,
        ValueRange{AccInit});

    {
      OpBuilder::InsertionGuard Guard(Builder);
      Builder.setInsertionPointToStart(For.getBody());

      Value AccArg = For.getRegionIterArgs().front();
      Value K0 = For.getInductionVar();
      auto KRangeTy = RankedTensorType::get({ChunkK}, IndexTy);
      Value KRange = Builder.create<tile::MakeRangeOp>(
          Loc, KRangeTy, Builder.getI32IntegerAttr(0),
          Builder.getI32IntegerAttr(ChunkK));
      Value KAbs = Builder.create<arith::AddIOp>(
          Loc, KRange, splat(Builder, Loc, K0, {ChunkK}));

      Value KExpanded = expand(Builder, Loc, KAbs, {ChunkK, 1}, 1);
      Value KBroadcast = broadcast(Builder, Loc, KExpanded, {ChunkK, NewG});
      Value GExpanded = expand(Builder, Loc, Gids, {1, NewG}, 0);
      Value GBroadcast = broadcast(Builder, Loc, GExpanded, {ChunkK, NewG});

      Value TreeNumIndex =
          Builder.create<arith::IndexCastOp>(Loc, IndexTy,
                                             BlockFunc.getArgument(2));
      Value TreeNum = splat(Builder, Loc, TreeNumIndex, {ChunkK, NewG});
      Value RowBase = Builder.create<arith::MulIOp>(Loc, KBroadcast, TreeNum);
      Value Offset = Builder.create<arith::AddIOp>(Loc, RowBase, GBroadcast);

      auto PtrTy = RankedTensorType::get(
          {ChunkK, NewG},
          cast<tile::PointerType>(
              cast<RankedTensorType>(InputPtr.getResult().getType())
                  .getElementType()));
      Value Ptr =
          Builder
              .create<tile::AddPtrOp>(Loc, PtrTy, InputPtr.getPtr(), Offset)
              .getResult();
      auto LoadTy = RankedTensorType::get({ChunkK, NewG}, I32Ty);
      Value Chunk = Builder.create<tile::LoadOp>(
          Loc, LoadTy, Ptr, Value(), Value(), Load.getCacheAttr(),
          Load.getEvictAttr(), Load.getIsVolatileAttr());

      auto ReduceTy = RankedTensorType::get({NewG}, I32Ty);
      auto Part = Builder.create<tile::ReduceOp>(
          Loc, TypeRange{ReduceTy}, ValueRange{Chunk},
          Builder.getI32IntegerAttr(0));
      buildI32AddCombiner(Builder, Loc, Part.getCombiner());

      Value Next =
          Builder.create<arith::AddIOp>(Loc, AccArg, Part.getResult().front());
      Builder.create<affine::AffineYieldOp>(Loc, Next);
    }

    Value Final = For.getResult(0);
    auto OldStoreAddPtr = Store.getPtr().getDefiningOp<tile::AddPtrOp>();
    auto OldStorePtrTy = cast<RankedTensorType>(OldStoreAddPtr.getType());
    auto StorePtrTy = RankedTensorType::get(
        {NewG}, cast<tile::PointerType>(OldStorePtrTy.getElementType()));
    Value StorePtr =
        Builder
            .create<tile::AddPtrOp>(Loc, StorePtrTy, OldStoreAddPtr.getPtr(),
                                    Gids)
            .getResult();
    Builder.create<tile::StoreOp>(Loc, StorePtr, Final, Value(),
                                  Store.getCacheAttr(), Store.getEvictAttr(),
                                  Store.getIgnoreCtaAttr());

    for (Operation *Op : llvm::reverse(OldOps))
      Op->erase();
  }
};

class TileLiftScheduleReductionsPass
    : public PassWrapper<TileLiftScheduleReductionsPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftScheduleReductionsPass)

  StringRef getArgument() const final { return "tilelift-schedule-reductions"; }

  StringRef getDescription() const final {
    return "Schedule large Tile IR reductions into in-kernel chunks.";
  }

  void runOnOperation() final { ReductionScheduler(getOperation()).run(); }
};

} // namespace

std::unique_ptr<Pass> createTileLiftScheduleReductionsPass() {
  return std::make_unique<TileLiftScheduleReductionsPass>();
}

} // namespace tile_lift
