#include "TileLift/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>

using namespace mlir;

namespace tile_lift {
namespace {

static std::optional<int64_t> constantInt(Value V) {
  auto Constant = V.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Attr)
    return std::nullopt;
  return Attr.getInt();
}

static bool isConstant(Value V, int64_t Expected) {
  std::optional<int64_t> Value = constantInt(V);
  return Value && *Value == Expected;
}

struct PositiveCondition {
  BlockArgument Counter;

  bool evaluate(int64_t Value) const { return Value > 0; }
};

static std::optional<PositiveCondition> matchPositiveCondition(Value Condition) {
  auto Cmp = Condition.getDefiningOp<arith::CmpIOp>();
  if (!Cmp)
    return std::nullopt;

  auto LhsArg = dyn_cast<BlockArgument>(Cmp.getLhs());
  auto RhsArg = dyn_cast<BlockArgument>(Cmp.getRhs());
  switch (Cmp.getPredicate()) {
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ugt:
    if (LhsArg && isConstant(Cmp.getRhs(), 0))
      return PositiveCondition{LhsArg};
    return std::nullopt;
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::uge:
    if (LhsArg && isConstant(Cmp.getRhs(), 1))
      return PositiveCondition{LhsArg};
    return std::nullopt;
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult:
    if (RhsArg && isConstant(Cmp.getLhs(), 0))
      return PositiveCondition{RhsArg};
    return std::nullopt;
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule:
    if (RhsArg && isConstant(Cmp.getLhs(), 1))
      return PositiveCondition{RhsArg};
    return std::nullopt;
  default:
    return std::nullopt;
  }
}

enum class CounterUpdateKind { Div, ShiftRight };

struct CounterUpdate {
  CounterUpdateKind Kind;
  int64_t Amount;

  std::optional<int64_t> apply(int64_t Value) const {
    if (Value < 0)
      return std::nullopt;
    switch (Kind) {
    case CounterUpdateKind::Div:
      if (Amount <= 1)
        return std::nullopt;
      return Value / Amount;
    case CounterUpdateKind::ShiftRight:
      if (Amount <= 0 || Amount >= 62)
        return std::nullopt;
      return Value >> Amount;
    }
    return std::nullopt;
  }
};

static std::optional<CounterUpdate>
matchCounterUpdate(Value Yielded, BlockArgument AfterCounter) {
  if (auto Div = Yielded.getDefiningOp<arith::DivSIOp>()) {
    if (Div.getLhs() == AfterCounter) {
      std::optional<int64_t> Amount = constantInt(Div.getRhs());
      if (Amount && *Amount > 1)
        return CounterUpdate{CounterUpdateKind::Div, *Amount};
    }
  }

  if (auto Div = Yielded.getDefiningOp<arith::DivUIOp>()) {
    if (Div.getLhs() == AfterCounter) {
      std::optional<int64_t> Amount = constantInt(Div.getRhs());
      if (Amount && *Amount > 1)
        return CounterUpdate{CounterUpdateKind::Div, *Amount};
    }
  }

  if (auto Shift = Yielded.getDefiningOp<arith::ShRSIOp>()) {
    if (Shift.getLhs() == AfterCounter) {
      std::optional<int64_t> Amount = constantInt(Shift.getRhs());
      if (Amount && *Amount > 0)
        return CounterUpdate{CounterUpdateKind::ShiftRight, *Amount};
    }
  }

  if (auto Shift = Yielded.getDefiningOp<arith::ShRUIOp>()) {
    if (Shift.getLhs() == AfterCounter) {
      std::optional<int64_t> Amount = constantInt(Shift.getRhs());
      if (Amount && *Amount > 0)
        return CounterUpdate{CounterUpdateKind::ShiftRight, *Amount};
    }
  }

  return std::nullopt;
}

static std::optional<int64_t> computeTripCount(int64_t Initial,
                                               PositiveCondition Condition,
                                               CounterUpdate Update) {
  constexpr int64_t MaxStaticTripCount = 1 << 20;
  int64_t Value = Initial;
  for (int64_t Count = 0; Count < MaxStaticTripCount; ++Count) {
    if (!Condition.evaluate(Value))
      return Count;
    std::optional<int64_t> Next = Update.apply(Value);
    if (!Next || *Next == Value)
      return std::nullopt;
    Value = *Next;
  }
  return std::nullopt;
}

static bool beforeRegionIsPure(scf::WhileOp While) {
  for (Operation &Op : While.getBeforeBody()->without_terminator())
    if (!isMemoryEffectFree(&Op))
      return false;
  return true;
}

static std::optional<unsigned> beforeArgIndex(Value V, Block *Before) {
  auto Arg = dyn_cast<BlockArgument>(V);
  if (!Arg || Arg.getOwner() != Before)
    return std::nullopt;
  return Arg.getArgNumber();
}

static FailureOr<SmallVector<unsigned, 4>>
conditionForwardingMap(scf::ConditionOp Condition, Block *Before) {
  SmallVector<unsigned, 4> Forwarded;
  Forwarded.reserve(Condition.getArgs().size());
  for (Value Arg : Condition.getArgs()) {
    std::optional<unsigned> Index = beforeArgIndex(Arg, Before);
    if (!Index)
      return failure();
    Forwarded.push_back(*Index);
  }
  return Forwarded;
}

struct CountedWhileMatch {
  int64_t TripCount;
  SmallVector<unsigned, 4> ResultToBeforeArg;
};

static FailureOr<CountedWhileMatch> matchCountedWhile(scf::WhileOp While) {
  if (!While.getBefore().hasOneBlock() || !While.getAfter().hasOneBlock())
    return failure();

  Block *Before = While.getBeforeBody();
  Block *After = While.getAfterBody();
  auto Condition = dyn_cast<scf::ConditionOp>(Before->getTerminator());
  auto Yield = dyn_cast<scf::YieldOp>(After->getTerminator());
  if (!Condition || !Yield)
    return failure();
  if (Yield.getNumOperands() != While.getInits().size())
    return failure();
  if (!beforeRegionIsPure(While))
    return failure();

  std::optional<PositiveCondition> Positive =
      matchPositiveCondition(Condition.getCondition());
  if (!Positive)
    return failure();
  if (Positive->Counter.getOwner() != Before)
    return failure();

  FailureOr<SmallVector<unsigned, 4>> Forwarded =
      conditionForwardingMap(Condition, Before);
  if (failed(Forwarded))
    return failure();

  unsigned CounterIndex = Positive->Counter.getArgNumber();
  if (CounterIndex >= While.getInits().size())
    return failure();

  auto ForwardedCounter =
      llvm::find(*Forwarded, static_cast<unsigned>(CounterIndex));
  if (ForwardedCounter == Forwarded->end())
    return failure();
  unsigned AfterCounterIndex = std::distance(Forwarded->begin(), ForwardedCounter);
  if (AfterCounterIndex >= After->getNumArguments())
    return failure();

  std::optional<int64_t> Initial = constantInt(While.getInits()[CounterIndex]);
  if (!Initial)
    return failure();

  std::optional<CounterUpdate> Update =
      matchCounterUpdate(Yield.getOperand(CounterIndex),
                         After->getArgument(AfterCounterIndex));
  if (!Update)
    return failure();

  std::optional<int64_t> TripCount =
      computeTripCount(*Initial, *Positive, *Update);
  if (!TripCount)
    return failure();

  return CountedWhileMatch{*TripCount, *Forwarded};
}

static bool rewriteCountedWhile(scf::WhileOp While,
                                const CountedWhileMatch &Match) {
  OpBuilder Builder(While);
  Location Loc = While.getLoc();
  Value Zero = Builder.create<arith::ConstantIndexOp>(Loc, 0);
  Value Trip = Builder.create<arith::ConstantIndexOp>(Loc, Match.TripCount);
  Value One = Builder.create<arith::ConstantIndexOp>(Loc, 1);

  auto For = Builder.create<scf::ForOp>(Loc, Zero, Trip, One, While.getInits());
  Block *Body = For.getBody();
  Operation *Terminator = Body->empty() ? nullptr : &Body->back();
  if (Terminator && Terminator->hasTrait<OpTrait::IsTerminator>())
    Builder.setInsertionPoint(Terminator);
  else
    Builder.setInsertionPointToEnd(Body);

  IRMapping Mapping;
  Block *After = While.getAfterBody();
  for (auto It : llvm::enumerate(Match.ResultToBeforeArg)) {
    Value BeforeValue = Body->getArgument(It.value() + 1);
    Mapping.map(After->getArgument(It.index()), BeforeValue);
  }

  for (Operation &Op : After->without_terminator())
    Builder.clone(Op, Mapping);

  auto Yield = cast<scf::YieldOp>(After->getTerminator());
  SmallVector<Value, 4> YieldValues;
  YieldValues.reserve(Yield.getNumOperands());
  for (Value Operand : Yield.getOperands())
    YieldValues.push_back(Mapping.lookupOrDefault(Operand));

  if (Terminator && Terminator->hasTrait<OpTrait::IsTerminator>())
    Terminator->erase();
  Builder.create<scf::YieldOp>(Yield.getLoc(), YieldValues);

  SmallVector<Value, 4> Replacements;
  Replacements.reserve(Match.ResultToBeforeArg.size());
  for (unsigned BeforeIndex : Match.ResultToBeforeArg)
    Replacements.push_back(For.getResult(BeforeIndex));
  While->replaceAllUsesWith(Replacements);
  While.erase();
  return true;
}

class TileLiftNormalizeScfWhilePass
    : public PassWrapper<TileLiftNormalizeScfWhilePass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftNormalizeScfWhilePass)

  StringRef getArgument() const final { return "tilelift-normalize-scf-while"; }

  StringRef getDescription() const final {
    return "Normalize provably counted scf.while loops to scf.for.";
  }

  void runOnOperation() final {
    SmallVector<scf::WhileOp, 8> Whiles;
    getOperation().walk([&](scf::WhileOp While) { Whiles.push_back(While); });

    for (scf::WhileOp While : Whiles) {
      FailureOr<CountedWhileMatch> Match = matchCountedWhile(While);
      if (failed(Match))
        continue;
      rewriteCountedWhile(While, *Match);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftNormalizeScfWhilePass() {
  return std::make_unique<TileLiftNormalizeScfWhilePass>();
}

} // namespace tile_lift
