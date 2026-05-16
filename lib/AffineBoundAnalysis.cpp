#include "TileLift/AffineBoundAnalysis.h"

#include "TileLift/TileIR.h"

#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace tile_lift {
namespace {

struct AffineBoundDomain {
  FlatLinearConstraints Domain;
  std::vector<SmallVector<int64_t, 8>> FlattenedExprs;
};

static std::optional<int64_t> constantInteger(Value V) {
  if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
    return constantInteger(Cast.getOperand());
  if (auto Cast = V.getDefiningOp<arith::IndexCastUIOp>())
    return constantInteger(Cast.getOperand());
  auto Constant = V.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Attr)
    return std::nullopt;
  return Attr.getInt();
}

static bool isIntegerCastLike(Operation &Op) {
  return isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
             arith::ExtUIOp, arith::TruncIOp>(Op);
}

static SmallVector<int64_t, 8> emptyConstraint(unsigned NumVars) {
  return SmallVector<int64_t, 8>(NumVars + 1, 0);
}

static void addVarEquality(FlatLinearConstraints &Domain, unsigned Lhs,
                           unsigned Rhs) {
  SmallVector<int64_t, 8> Eq = emptyConstraint(Domain.getNumVars());
  Eq[Lhs] = 1;
  Eq[Rhs] = -1;
  Domain.addEquality(Eq);
}

static void addProgramIdFacts(FlatLinearConstraints &Domain,
                              DenseMap<Value, unsigned> &ValueToVar,
                              tile::GetProgramIdOp ProgramId, unsigned Pos) {
  Domain.addBound(presburger::BoundType::LB, Pos, 0);

  std::optional<unsigned> GridUpper;
  for (auto It : ValueToVar) {
    Value Other = It.first;
    auto NumPrograms = Other.getDefiningOp<tile::GetNumProgramsOp>();
    if (NumPrograms && NumPrograms.getAxis() == ProgramId.getAxis()) {
      GridUpper = It.second;
      break;
    }
  }

  if (!GridUpper) {
    for (auto It : ValueToVar) {
      Value Other = It.first;
      if (auto Cast = Other.getDefiningOp<arith::IndexCastOp>())
        Other = Cast.getOperand();
      auto Div = Other.getDefiningOp<arith::DivSIOp>();
      if (!Div)
        continue;
      std::optional<int64_t> Divisor = constantInteger(Div.getRhs());
      if (!Divisor || *Divisor <= 0)
        continue;
      if (GridUpper)
        return;
      GridUpper = It.second;
    }
  }

  if (GridUpper) {
    SmallVector<int64_t, 8> LessThanUpper = emptyConstraint(Domain.getNumVars());
    LessThanUpper[Pos] = -1;
    LessThanUpper[*GridUpper] = 1;
    LessThanUpper.back() = -1;
    Domain.addInequality(LessThanUpper);
  }
}

static unsigned ensureValueVar(FlatLinearConstraints &Domain,
                               DenseMap<Value, unsigned> &ValueToVar,
                               Value V) {
  auto Existing = ValueToVar.find(V);
  if (Existing != ValueToVar.end())
    return Existing->second;
  unsigned Pos = Domain.appendVar(presburger::VarKind::Local);
  ValueToVar[V] = Pos;
  return Pos;
}

static void addValueFacts(FlatLinearConstraints &Domain,
                          DenseMap<Value, unsigned> &ValueToVar,
                          DenseSet<Value> &Visited, Value V, unsigned Pos,
                          IntegerValueBoundLookup LookupValueBounds) {
  if (std::optional<IntegerValueBounds> Bounds = LookupValueBounds(V)) {
    if (Bounds->Lower)
      Domain.addBound(presburger::BoundType::LB, Pos, *Bounds->Lower);
    if (Bounds->Upper)
      Domain.addBound(presburger::BoundType::UB, Pos, *Bounds->Upper);
  }

  if (std::optional<int64_t> Constant = constantInteger(V))
    Domain.addBound(presburger::BoundType::EQ, Pos, *Constant);

  if (auto ProgramId = V.getDefiningOp<tile::GetProgramIdOp>())
    addProgramIdFacts(Domain, ValueToVar, ProgramId, Pos);
  if (V.getDefiningOp<tile::GetNumProgramsOp>())
    Domain.addBound(presburger::BoundType::LB, Pos, 1);

  if (!Visited.insert(V).second)
    return;

  Operation *Def = V.getDefiningOp();
  if (!Def || Def->getNumResults() != 1)
    return;

  if (Def->getNumOperands() == 1 && isIntegerCastLike(*Def)) {
    Value Src = Def->getOperand(0);
    unsigned SrcPos = ensureValueVar(Domain, ValueToVar, Src);
    addVarEquality(Domain, Pos, SrcPos);
    addValueFacts(Domain, ValueToVar, Visited, Src, SrcPos,
                  LookupValueBounds);
    return;
  }

  if (auto Add = dyn_cast<arith::AddIOp>(Def)) {
    Value Lhs = Add.getLhs();
    Value Rhs = Add.getRhs();
    unsigned LhsPos = ensureValueVar(Domain, ValueToVar, Lhs);
    unsigned RhsPos = ensureValueVar(Domain, ValueToVar, Rhs);
    addValueFacts(Domain, ValueToVar, Visited, Lhs, LhsPos,
                  LookupValueBounds);
    addValueFacts(Domain, ValueToVar, Visited, Rhs, RhsPos,
                  LookupValueBounds);
    SmallVector<int64_t, 8> Eq = emptyConstraint(Domain.getNumVars());
    Eq[Pos] = -1;
    Eq[LhsPos] = 1;
    Eq[RhsPos] = 1;
    Domain.addEquality(Eq);
    return;
  }

  if (auto Sub = dyn_cast<arith::SubIOp>(Def)) {
    Value Lhs = Sub.getLhs();
    Value Rhs = Sub.getRhs();
    unsigned LhsPos = ensureValueVar(Domain, ValueToVar, Lhs);
    unsigned RhsPos = ensureValueVar(Domain, ValueToVar, Rhs);
    addValueFacts(Domain, ValueToVar, Visited, Lhs, LhsPos,
                  LookupValueBounds);
    addValueFacts(Domain, ValueToVar, Visited, Rhs, RhsPos,
                  LookupValueBounds);
    SmallVector<int64_t, 8> Eq = emptyConstraint(Domain.getNumVars());
    Eq[Pos] = -1;
    Eq[LhsPos] = 1;
    Eq[RhsPos] = -1;
    Domain.addEquality(Eq);
    return;
  }

  if (auto Mul = dyn_cast<arith::MulIOp>(Def)) {
    Value Factor = Mul.getLhs();
    std::optional<int64_t> Constant = constantInteger(Mul.getRhs());
    if (!Constant) {
      Factor = Mul.getRhs();
      Constant = constantInteger(Mul.getLhs());
    }
    if (Constant) {
      unsigned FactorPos = ensureValueVar(Domain, ValueToVar, Factor);
      addValueFacts(Domain, ValueToVar, Visited, Factor, FactorPos,
                    LookupValueBounds);
      SmallVector<int64_t, 8> Eq = emptyConstraint(Domain.getNumVars());
      Eq[Pos] = -1;
      Eq[FactorPos] = *Constant;
      Domain.addEquality(Eq);
      return;
    }
  }

  if (auto Div = dyn_cast<arith::DivSIOp>(Def)) {
    std::optional<int64_t> Divisor = constantInteger(Div.getRhs());
    if (!Divisor || *Divisor <= 0)
      return;

    Value Dividend = Div.getLhs();
    unsigned DividendPos = ensureValueVar(Domain, ValueToVar, Dividend);
    addValueFacts(Domain, ValueToVar, Visited, Dividend, DividendPos,
                  LookupValueBounds);

    // CUDA size-like values are non-negative in the cases this analysis is
    // used for, so signed division by a positive constant has Euclidean
    // remainder bounds.
    SmallVector<int64_t, 8> Lower = emptyConstraint(Domain.getNumVars());
    Lower[DividendPos] = 1;
    Lower[Pos] = -*Divisor;
    Domain.addInequality(Lower);

    SmallVector<int64_t, 8> Upper = emptyConstraint(Domain.getNumVars());
    Upper[DividendPos] = -1;
    Upper[Pos] = *Divisor;
    Upper.back() = *Divisor - 1;
    Domain.addInequality(Upper);
  }
}

static void padFlattenedExprs(std::vector<SmallVector<int64_t, 8>> &Exprs,
                              unsigned NumVars) {
  for (SmallVector<int64_t, 8> &Expr : Exprs) {
    int64_t Constant = Expr.back();
    Expr.pop_back();
    Expr.resize(NumVars, 0);
    Expr.push_back(Constant);
  }
}

static FailureOr<AffineBoundDomain>
buildAffineBoundDomain(AffineMap Map, ValueRange Operands,
                       IntegerValueBoundLookup LookupValueBounds) {
  if (Map.getNumInputs() != Operands.size())
    return failure();

  FlatLinearConstraints Domain(Map.getNumDims(), Map.getNumSymbols(), 0);
  std::vector<SmallVector<int64_t, 8>> FlattenedExprs;
  if (failed(getFlattenedAffineExprs(Map, &FlattenedExprs, &Domain)))
    return failure();

  DenseMap<Value, unsigned> ValueToVar;
  DenseSet<Value> Visited;
  for (auto It : llvm::enumerate(Operands)) {
    unsigned Pos = It.index();
    Value Operand = It.value();
    auto Existing = ValueToVar.find(Operand);
    if (Existing != ValueToVar.end())
      addVarEquality(Domain, Pos, Existing->second);
    else
      ValueToVar[Operand] = Pos;
    addValueFacts(Domain, ValueToVar, Visited, Operand, Pos,
                  LookupValueBounds);
  }

  padFlattenedExprs(FlattenedExprs, Domain.getNumVars());
  return AffineBoundDomain{std::move(Domain), std::move(FlattenedExprs)};
}

static FailureOr<int64_t> proveUniformFlatExpr(
    const FlatLinearConstraints &Domain, ArrayRef<int64_t> Expr) {
  std::optional<SmallVector<presburger::MPInt, 8>> Sample =
      Domain.findIntegerSample();
  if (!Sample)
    return failure();
  if (Expr.size() != Sample->size() + 1)
    return failure();

  int64_t Value = Expr.back();
  for (auto It : llvm::enumerate(*Sample))
    Value += Expr[It.index()] * static_cast<int64_t>(It.value());

  SmallVector<int64_t, 8> Greater(Expr.begin(), Expr.end());
  Greater.back() -= Value + 1;
  FlatLinearConstraints HasGreater = Domain;
  HasGreater.addInequality(Greater);
  if (!HasGreater.isIntegerEmpty())
    return failure();

  SmallVector<int64_t, 8> Lesser;
  Lesser.reserve(Expr.size());
  for (int64_t Coeff : Expr)
    Lesser.push_back(-Coeff);
  Lesser.back() += Value - 1;
  FlatLinearConstraints HasLesser = Domain;
  HasLesser.addInequality(Lesser);
  if (!HasLesser.isIntegerEmpty())
    return failure();

  return Value;
}

} // namespace

FailureOr<SmallVector<int64_t, 4>>
proveUniformAffineBound(AffineMap Map, ValueRange Operands,
                        IntegerValueBoundLookup LookupValueBounds) {
  FailureOr<AffineBoundDomain> BoundDomain =
      buildAffineBoundDomain(Map, Operands, LookupValueBounds);
  if (failed(BoundDomain))
    return failure();

  SmallVector<int64_t, 4> Constants;
  for (ArrayRef<int64_t> Expr : BoundDomain->FlattenedExprs) {
    FailureOr<int64_t> Constant =
        proveUniformFlatExpr(BoundDomain->Domain, Expr);
    if (failed(Constant))
      return failure();
    Constants.push_back(*Constant);
  }
  return Constants;
}

FailureOr<SmallVector<int64_t, 4>>
computeMaxAffineBound(AffineMap Map, ValueRange Operands,
                      IntegerValueBoundLookup LookupValueBounds) {
  FailureOr<AffineBoundDomain> BoundDomain =
      buildAffineBoundDomain(Map, Operands, LookupValueBounds);
  if (failed(BoundDomain))
    return failure();

  SmallVector<int64_t, 4> MaxBounds;
  for (ArrayRef<int64_t> Expr : BoundDomain->FlattenedExprs) {
    FlatLinearConstraints Bounded = BoundDomain->Domain;
    unsigned ExprVar = Bounded.appendVar(presburger::VarKind::Local);
    SmallVector<int64_t, 8> Eq;
    Eq.reserve(Expr.size() + 1);
    for (int64_t Coeff : Expr.drop_back())
      Eq.push_back(-Coeff);
    Eq.push_back(1);
    Eq.push_back(-Expr.back());
    Bounded.addEquality(Eq);

    std::optional<int64_t> Max =
        Bounded.getConstantBound64(presburger::BoundType::UB, ExprVar);
    if (!Max)
      return failure();
    MaxBounds.push_back(*Max);
  }

  return MaxBounds;
}

} // namespace tile_lift
