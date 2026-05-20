#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>

using namespace mlir;

namespace tile_lift {
namespace {

class NonNegativeAnalysis {
public:
  bool isKnownNonNegative(Value V) {
    auto It = Cache.find(V);
    if (It != Cache.end())
      return It->second;

    if (!Active.insert(V).second)
      return remember(V, false);

    bool Result = compute(V);
    Active.erase(V);
    return remember(V, Result);
  }

private:
  bool remember(Value V, bool Result) {
    Cache[V] = Result;
    return Result;
  }

  std::optional<int64_t> constantInt(Value V) const {
    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      V = Splat.getSrc();

    auto Constant = V.getDefiningOp<arith::ConstantOp>();
    if (!Constant)
      return std::nullopt;
    auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
    if (!Attr)
      return std::nullopt;
    return Attr.getInt();
  }

  bool constantIsNonNegative(Value V) const {
    std::optional<int64_t> Constant = constantInt(V);
    return Constant && *Constant >= 0;
  }

  bool constantIsPositive(Value V) const {
    std::optional<int64_t> Constant = constantInt(V);
    return Constant && *Constant > 0;
  }

  bool compute(Value V) {
    if (constantIsNonNegative(V))
      return true;

    Operation *Def = V.getDefiningOp();
    if (!Def) {
      if (auto Arg = dyn_cast<BlockArgument>(V)) {
        if (auto Parallel =
                dyn_cast_or_null<affine::AffineParallelOp>(Arg.getOwner()->getParentOp())) {
          unsigned ArgNumber = Arg.getArgNumber();
          AffineMap LowerMap = Parallel.getLowerBoundsMap();
          if (ArgNumber < LowerMap.getNumResults()) {
            auto Lower =
                LowerMap.getResult(ArgNumber).dyn_cast<AffineConstantExpr>();
            return Lower && Lower.getValue() >= 0;
          }
        }
      }
      return false;
    }

    if (isa<tile::GetProgramIdOp>(Def))
      return true;

    if (auto Range = dyn_cast<tile::MakeRangeOp>(Def))
      return Range.getStart() >= 0;

    if (auto Splat = dyn_cast<tile::SplatOp>(Def))
      return isKnownNonNegative(Splat.getSrc());

    if (auto Cast = dyn_cast<arith::IndexCastOp>(Def))
      return isKnownNonNegative(Cast.getIn());

    if (auto Ext = dyn_cast<arith::ExtSIOp>(Def))
      return isKnownNonNegative(Ext.getIn());

    if (auto Ext = dyn_cast<arith::ExtUIOp>(Def))
      return true;

    if (auto Add = dyn_cast<arith::AddIOp>(Def))
      return isKnownNonNegative(Add.getLhs()) &&
             isKnownNonNegative(Add.getRhs());

    if (auto Mul = dyn_cast<arith::MulIOp>(Def)) {
      if (constantIsPositive(Mul.getLhs()))
        return isKnownNonNegative(Mul.getRhs());
      if (constantIsPositive(Mul.getRhs()))
        return isKnownNonNegative(Mul.getLhs());
    }

    if (auto Div = dyn_cast<arith::DivSIOp>(Def))
      return isKnownNonNegative(Div.getLhs()) &&
             constantIsPositive(Div.getRhs());

    if (isa<arith::DivUIOp>(Def))
      return true;

    if (auto Rem = dyn_cast<arith::RemSIOp>(Def))
      return isKnownNonNegative(Rem.getLhs()) &&
             constantIsPositive(Rem.getRhs());

    if (isa<arith::RemUIOp>(Def))
      return true;

    if (isa<arith::ShRUIOp>(Def))
      return true;

    if (auto And = dyn_cast<arith::AndIOp>(Def))
      return isKnownNonNegative(And.getLhs()) ||
             isKnownNonNegative(And.getRhs());

    return false;
  }

  DenseMap<Value, bool> Cache;
  DenseSet<Value> Active;
};

static std::optional<int64_t> constantInt(Value V) {
  if (auto Splat = V.getDefiningOp<tile::SplatOp>())
    V = Splat.getSrc();

  auto Constant = V.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Attr)
    return std::nullopt;
  return Attr.getInt();
}

static bool isConstant(Value V, int64_t Expected) {
  std::optional<int64_t> Constant = constantInt(V);
  return Constant && *Constant == Expected;
}

static void eraseDeadPureOp(Operation *Op) {
  if (!Op || !Op->use_empty() || !isMemoryEffectFree(Op))
    return;

  SmallVector<Value, 4> Operands(Op->getOperands());
  Op->erase();
  for (Value Operand : Operands)
    eraseDeadPureOp(Operand.getDefiningOp());
}

enum class TruthValue { Unknown, False, True };

static TruthValue truth(bool Value) {
  return Value ? TruthValue::True : TruthValue::False;
}

static bool evalSignedPredicate(arith::CmpIPredicate Predicate, int64_t Lhs,
                                int64_t Rhs) {
  switch (Predicate) {
  case arith::CmpIPredicate::eq:
    return Lhs == Rhs;
  case arith::CmpIPredicate::ne:
    return Lhs != Rhs;
  case arith::CmpIPredicate::slt:
    return Lhs < Rhs;
  case arith::CmpIPredicate::sle:
    return Lhs <= Rhs;
  case arith::CmpIPredicate::sgt:
    return Lhs > Rhs;
  case arith::CmpIPredicate::sge:
    return Lhs >= Rhs;
  case arith::CmpIPredicate::ult:
    return static_cast<uint64_t>(Lhs) < static_cast<uint64_t>(Rhs);
  case arith::CmpIPredicate::ule:
    return static_cast<uint64_t>(Lhs) <= static_cast<uint64_t>(Rhs);
  case arith::CmpIPredicate::ugt:
    return static_cast<uint64_t>(Lhs) > static_cast<uint64_t>(Rhs);
  case arith::CmpIPredicate::uge:
    return static_cast<uint64_t>(Lhs) >= static_cast<uint64_t>(Rhs);
  }
  llvm_unreachable("unknown integer comparison predicate");
}

static TruthValue cmpTruthValue(arith::CmpIOp Cmp,
                                NonNegativeAnalysis &Analysis) {
  Value Lhs = Cmp.getLhs();
  Value Rhs = Cmp.getRhs();
  arith::CmpIPredicate Predicate = Cmp.getPredicate();

  std::optional<int64_t> LhsConst = constantInt(Lhs);
  std::optional<int64_t> RhsConst = constantInt(Rhs);
  if (LhsConst && RhsConst)
    return truth(evalSignedPredicate(Predicate, *LhsConst, *RhsConst));

  if (RhsConst && Analysis.isKnownNonNegative(Lhs)) {
    switch (Predicate) {
    case arith::CmpIPredicate::eq:
      if (*RhsConst < 0)
        return TruthValue::False;
      break;
    case arith::CmpIPredicate::ne:
      if (*RhsConst < 0)
        return TruthValue::True;
      break;
    case arith::CmpIPredicate::slt:
      if (*RhsConst <= 0)
        return TruthValue::False;
      break;
    case arith::CmpIPredicate::sle:
      if (*RhsConst < 0)
        return TruthValue::False;
      break;
    case arith::CmpIPredicate::sgt:
      if (*RhsConst < 0)
        return TruthValue::True;
      break;
    case arith::CmpIPredicate::sge:
      if (*RhsConst <= 0)
        return TruthValue::True;
      break;
    default:
      break;
    }
  }

  if (LhsConst && Analysis.isKnownNonNegative(Rhs)) {
    switch (Predicate) {
    case arith::CmpIPredicate::eq:
      if (*LhsConst < 0)
        return TruthValue::False;
      break;
    case arith::CmpIPredicate::ne:
      if (*LhsConst < 0)
        return TruthValue::True;
      break;
    case arith::CmpIPredicate::slt:
      if (*LhsConst < 0)
        return TruthValue::True;
      break;
    case arith::CmpIPredicate::sle:
      if (*LhsConst <= 0)
        return TruthValue::True;
      break;
    case arith::CmpIPredicate::sgt:
      if (*LhsConst <= 0)
        return TruthValue::False;
      break;
    case arith::CmpIPredicate::sge:
      if (*LhsConst < 0)
        return TruthValue::False;
      break;
    default:
      break;
    }
  }

  return TruthValue::Unknown;
}

static TruthValue conditionTruthValue(Value Condition,
                                      NonNegativeAnalysis &Analysis) {
  if (std::optional<int64_t> Constant = constantInt(Condition))
    return truth(*Constant != 0);

  if (auto Cmp = Condition.getDefiningOp<arith::CmpIOp>())
    return cmpTruthValue(Cmp, Analysis);

  return TruthValue::Unknown;
}

struct TileLiftSimplifyIndexArithPass
    : PassWrapper<TileLiftSimplifyIndexArithPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftSimplifyIndexArithPass)

  StringRef getArgument() const final {
    return "tilelift-simplify-index-arith";
  }

  StringRef getDescription() const final {
    return "Simplify canonical index arithmetic before TileIR lowering";
  }

  void getDependentDialects(DialectRegistry &Registry) const final {
    Registry.insert<affine::AffineDialect, arith::ArithDialect,
                    func::FuncDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    ModuleOp Module = getOperation();
    NonNegativeAnalysis Analysis;
    SmallVector<std::pair<arith::SelectOp, Value>, 8> Rewrites;

    Module.walk([&](arith::SelectOp Select) {
      switch (conditionTruthValue(Select.getCondition(), Analysis)) {
      case TruthValue::True:
        Rewrites.push_back({Select, Select.getTrueValue()});
        break;
      case TruthValue::False:
        Rewrites.push_back({Select, Select.getFalseValue()});
        break;
      case TruthValue::Unknown:
        break;
      }
    });

    for (auto [Select, Replacement] : Rewrites) {
      if (!Select || Select->use_empty())
        continue;
      Select.getResult().replaceAllUsesWith(Replacement);
      eraseDeadPureOp(Select);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftSimplifyIndexArithPass() {
  return std::make_unique<TileLiftSimplifyIndexArithPass>();
}

} // namespace tile_lift
