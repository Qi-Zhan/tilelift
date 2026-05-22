#include "TileLift/AffineBoundAnalysis.h"

#include "TileLift/TileIR.h"

#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <functional>
#include <limits>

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
    SmallVector<int64_t, 8> LessThanUpper =
        emptyConstraint(Domain.getNumVars());
    LessThanUpper[Pos] = -1;
    LessThanUpper[*GridUpper] = 1;
    LessThanUpper.back() = -1;
    Domain.addInequality(LessThanUpper);
  }
}

static unsigned ensureValueVar(FlatLinearConstraints &Domain,
                               DenseMap<Value, unsigned> &ValueToVar, Value V) {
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
    addValueFacts(Domain, ValueToVar, Visited, Src, SrcPos, LookupValueBounds);
    return;
  }

  if (auto Add = dyn_cast<arith::AddIOp>(Def)) {
    Value Lhs = Add.getLhs();
    Value Rhs = Add.getRhs();
    unsigned LhsPos = ensureValueVar(Domain, ValueToVar, Lhs);
    unsigned RhsPos = ensureValueVar(Domain, ValueToVar, Rhs);
    addValueFacts(Domain, ValueToVar, Visited, Lhs, LhsPos, LookupValueBounds);
    addValueFacts(Domain, ValueToVar, Visited, Rhs, RhsPos, LookupValueBounds);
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
    addValueFacts(Domain, ValueToVar, Visited, Lhs, LhsPos, LookupValueBounds);
    addValueFacts(Domain, ValueToVar, Visited, Rhs, RhsPos, LookupValueBounds);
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
    return;
  }

  if (auto Select = dyn_cast<arith::SelectOp>(Def)) {
    auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp)
      return;

    Value TrueValue = Select.getTrueValue();
    Value FalseValue = Select.getFalseValue();
    Value Lhs = Cmp.getLhs();
    Value Rhs = Cmp.getRhs();

    if (Cmp.getPredicate() == arith::CmpIPredicate::slt && TrueValue == Lhs &&
        FalseValue == Rhs) {
      unsigned LhsPos = ensureValueVar(Domain, ValueToVar, Lhs);
      unsigned RhsPos = ensureValueVar(Domain, ValueToVar, Rhs);
      addValueFacts(Domain, ValueToVar, Visited, Lhs, LhsPos,
                    LookupValueBounds);
      addValueFacts(Domain, ValueToVar, Visited, Rhs, RhsPos,
                    LookupValueBounds);

      SmallVector<int64_t, 8> Upper = emptyConstraint(Domain.getNumVars());
      Upper[Pos] = -1;
      Upper[RhsPos] = 1;
      Domain.addInequality(Upper);
      return;
    }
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

static void padFlatExpr(SmallVector<int64_t, 8> &Expr, unsigned NumVars) {
  int64_t Constant = Expr.back();
  Expr.pop_back();
  Expr.resize(NumVars, 0);
  Expr.push_back(Constant);
}

static FailureOr<int64_t> constantAffineExpr(AffineExpr Expr) {
  if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
    return Constant.getValue();
  return failure();
}

static bool collectLinearInputExpr(AffineExpr Expr,
                                   MutableArrayRef<int64_t> Coeffs,
                                   int64_t &Constant, unsigned NumDims) {
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
    if (Dim.getPosition() >= NumDims || Dim.getPosition() >= Coeffs.size())
      return false;
    ++Coeffs[Dim.getPosition()];
    return true;
  }

  if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
    unsigned Pos = NumDims + Symbol.getPosition();
    if (Pos >= Coeffs.size())
      return false;
    ++Coeffs[Pos];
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
    return collectLinearInputExpr(Binary.getLHS(), Coeffs, Constant, NumDims) &&
           collectLinearInputExpr(Binary.getRHS(), Coeffs, Constant, NumDims);

  if (Binary.getKind() != AffineExprKind::Mul)
    return false;

  FailureOr<int64_t> LhsConstant = constantAffineExpr(Binary.getLHS());
  FailureOr<int64_t> RhsConstant = constantAffineExpr(Binary.getRHS());
  AffineExpr NonConstant;
  int64_t Scale = 0;
  if (succeeded(LhsConstant)) {
    Scale = *LhsConstant;
    NonConstant = Binary.getRHS();
  } else if (succeeded(RhsConstant)) {
    Scale = *RhsConstant;
    NonConstant = Binary.getLHS();
  } else {
    return false;
  }

  SmallVector<int64_t, 8> Inner(Coeffs.size(), 0);
  int64_t InnerConstant = 0;
  if (!collectLinearInputExpr(NonConstant, Inner, InnerConstant, NumDims))
    return false;
  for (auto It : llvm::enumerate(Inner))
    Coeffs[It.index()] += Scale * It.value();
  Constant += Scale * InnerConstant;
  return true;
}

static FailureOr<FlatLinearConstraints>
buildInputDomain(unsigned NumDims, unsigned NumSymbols, ValueRange Operands,
                 IntegerValueBoundLookup LookupValueBounds) {
  if (NumDims + NumSymbols != Operands.size())
    return failure();

  FlatLinearConstraints Domain(NumDims, NumSymbols, 0);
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
    addValueFacts(Domain, ValueToVar, Visited, Operand, Pos, LookupValueBounds);
  }
  return Domain;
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
    addValueFacts(Domain, ValueToVar, Visited, Operand, Pos, LookupValueBounds);
  }

  padFlattenedExprs(FlattenedExprs, Domain.getNumVars());
  return AffineBoundDomain{std::move(Domain), std::move(FlattenedExprs)};
}

static FailureOr<int64_t>
proveUniformFlatExpr(const FlatLinearConstraints &Domain,
                     ArrayRef<int64_t> Expr) {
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

static AffineExpr inputExpr(unsigned Input, unsigned NumDims,
                            MLIRContext *Context) {
  if (Input < NumDims)
    return getAffineDimExpr(Input, Context);
  return getAffineSymbolExpr(Input - NumDims, Context);
}

static bool proveCandidateUpper(AffineMap Map, AffineMap Candidate,
                                ValueRange Operands,
                                IntegerValueBoundLookup LookupValueBounds) {
  if (Map.getNumResults() != Candidate.getNumResults() ||
      Map.getNumDims() != Candidate.getNumDims() ||
      Map.getNumSymbols() != Candidate.getNumSymbols())
    return false;

  MLIRContext *Context = Map.getContext();
  for (auto It : llvm::zip_equal(Map.getResults(), Candidate.getResults())) {
    AffineMap CompareMap =
        AffineMap::get(Map.getNumDims(), Map.getNumSymbols(),
                       {std::get<0>(It), std::get<1>(It)}, Context);
    FailureOr<AffineBoundDomain> Domain =
        buildAffineBoundDomain(CompareMap, Operands, LookupValueBounds);
    if (failed(Domain) || Domain->FlattenedExprs.size() != 2)
      return false;

    ArrayRef<int64_t> Original = Domain->FlattenedExprs[0];
    ArrayRef<int64_t> Upper = Domain->FlattenedExprs[1];
    SmallVector<int64_t, 8> OriginalGreater;
    OriginalGreater.reserve(Original.size());
    for (auto Coeffs : llvm::zip_equal(Original, Upper))
      OriginalGreater.push_back(std::get<0>(Coeffs) - std::get<1>(Coeffs));
    OriginalGreater.back() -= 1;

    FlatLinearConstraints HasOriginalGreater = Domain->Domain;
    HasOriginalGreater.addInequality(OriginalGreater);
    if (!HasOriginalGreater.isIntegerEmpty())
      return false;
  }
  return true;
}

} // namespace

static FailureOr<SmallVector<int64_t, 4>>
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

static AffineBoundResult constantBoundResult(AffineMap SourceMap,
                                             ArrayRef<int64_t> Constants,
                                             bool RequiresRuntimeMask) {
  SmallVector<AffineExpr, 4> Exprs;
  MLIRContext *Context = SourceMap.getContext();
  for (int64_t Constant : Constants)
    Exprs.push_back(getAffineConstantExpr(Constant, Context));
  return AffineBoundResult{
      AffineMap::get(/*dimCount=*/0, /*symbolCount=*/0, Exprs, Context), {},
      RequiresRuntimeMask};
}

static bool proveFloorDivAtMost(const FlatLinearConstraints &Domain,
                                ArrayRef<int64_t> Numerator,
                                ArrayRef<int64_t> Denominator,
                                int64_t Bound) {
  SmallVector<int64_t, 8> Violation;
  Violation.reserve(Numerator.size());
  for (auto It : llvm::zip_equal(Numerator, Denominator))
    Violation.push_back(std::get<0>(It) - (Bound + 1) * std::get<1>(It));

  FlatLinearConstraints MaybeViolation = Domain;
  MaybeViolation.addInequality(Violation);
  return MaybeViolation.isIntegerEmpty();
}

static FailureOr<int64_t>
proveFloorDivMax(const FlatLinearConstraints &Domain,
                 ArrayRef<int64_t> Numerator, ArrayRef<int64_t> Denominator) {
  auto Proven = [&](int64_t Bound) {
    return proveFloorDivAtMost(Domain, Numerator, Denominator, Bound);
  };

  if (Proven(0))
    return 0;

  int64_t Low = 0;
  int64_t High = 1;
  while (!Proven(High)) {
    if (High > (std::numeric_limits<int64_t>::max() - 1) / 2)
      return failure();
    Low = High;
    High = High * 2 + 1;
  }

  while (Low + 1 < High) {
    int64_t Mid = Low + (High - Low) / 2;
    if (Proven(Mid))
      High = Mid;
    else
      Low = Mid;
  }
  return High;
}

static FailureOr<int64_t>
proveSemiAffineFloorDivMax(const FlatLinearConstraints &Domain, AffineExpr Expr,
                           unsigned NumDims, unsigned NumInputs) {
  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary || Binary.getKind() != AffineExprKind::FloorDiv)
    return failure();

  SmallVector<int64_t, 8> Numerator(NumInputs, 0);
  SmallVector<int64_t, 8> Denominator(NumInputs, 0);
  int64_t NumeratorConstant = 0;
  int64_t DenominatorConstant = 0;
  if (!collectLinearInputExpr(Binary.getLHS(), Numerator, NumeratorConstant,
                              NumDims) ||
      !collectLinearInputExpr(Binary.getRHS(), Denominator, DenominatorConstant,
                              NumDims))
    return failure();

  Numerator.push_back(NumeratorConstant);
  Denominator.push_back(DenominatorConstant);
  padFlatExpr(Numerator, Domain.getNumVars());
  padFlatExpr(Denominator, Domain.getNumVars());
  return proveFloorDivMax(Domain, Numerator, Denominator);
}

static FailureOr<AffineBoundResult>
computeMaxAffineBoundExpr(AffineMap Map, ValueRange Operands,
                          IntegerValueBoundLookup LookupValueBounds) {
  FailureOr<AffineBoundDomain> BoundDomain =
      buildAffineBoundDomain(Map, Operands, LookupValueBounds);
  if (failed(BoundDomain) || Map.getNumInputs() != Operands.size())
    return failure();

  MLIRContext *Context = Map.getContext();
  SmallVector<int64_t, 4> Constants;
  bool HasConstantMax = true;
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
    if (!Max) {
      HasConstantMax = false;
      break;
    }
    Constants.push_back(*Max);
  }
  if (HasConstantMax)
    return constantBoundResult(Map, Constants, /*RequiresRuntimeMask=*/true);

  SmallVector<bool, 8> ProjectedInputs(Operands.size(), false);
  SmallVector<unsigned, 4> ProjectedPositions;
  for (auto It : llvm::enumerate(Operands)) {
    std::optional<IntegerValueBounds> Bounds = LookupValueBounds(It.value());
    if (!Bounds || !Bounds->Lower || !Bounds->Upper)
      continue;
    ProjectedInputs[It.index()] = true;
    // computeMaxAffineBoundExpr inserts the optimized result as leading
    // dim 0, so original map inputs shift right by one column.
    ProjectedPositions.push_back(static_cast<unsigned>(It.index()) + 1);
  }
  if (ProjectedPositions.empty())
    return failure();

  SmallVector<unsigned, 4> KeptDimInputs;
  SmallVector<unsigned, 4> KeptSymbolInputs;
  SmallVector<Value, 4> NewOperands;
  for (unsigned Input = 0; Input < Operands.size(); ++Input) {
    if (ProjectedInputs[Input])
      continue;
    if (Input < Map.getNumDims())
      KeptDimInputs.push_back(Input);
    else
      KeptSymbolInputs.push_back(Input);
    NewOperands.push_back(Operands[Input]);
  }

  SmallVector<AffineExpr, 4> ResultExprs;
  SmallVector<AffineExpr, 4> SameArityExprs;
  llvm::sort(ProjectedPositions, std::greater<unsigned>());
  for (ArrayRef<int64_t> Expr : BoundDomain->FlattenedExprs) {
    FlatLinearConstraints Projected = BoundDomain->Domain;
    unsigned ExprPos = Projected.insertDimVar(/*pos=*/0);
    SmallVector<int64_t, 8> Eq(Projected.getNumVars() + 1, 0);
    Eq[ExprPos] = 1;
    for (unsigned I = 0, E = Expr.size() - 1; I < E; ++I)
      Eq[I + 1] = -Expr[I];
    Eq.back() = -Expr.back();
    Projected.addEquality(Eq);

    for (unsigned Pos : ProjectedPositions)
      Projected.projectOut(Pos);
    if (Projected.getNumLocalVars() != 0)
      Projected.projectOut(
          Projected.getVarKindOffset(presburger::VarKind::Local),
          Projected.getNumLocalVars());

    SmallVector<AffineMap, 1> LowerBounds(1);
    SmallVector<AffineMap, 1> UpperBounds(1);
    Projected.getSliceBounds(/*offset=*/0, /*num=*/1, Context, &LowerBounds,
                             &UpperBounds, /*closedUB=*/true);
    AffineMap Upper = UpperBounds.front();
    if (!Upper || Upper.getNumResults() != 1)
      return failure();

    AffineExpr UpperExpr = Upper.getResult(0);
    ResultExprs.push_back(UpperExpr);

    DenseMap<AffineExpr, AffineExpr> SameArityReplacements;
    for (auto It : llvm::enumerate(KeptDimInputs)) {
      SameArityReplacements[getAffineDimExpr(It.index(), Context)] =
          inputExpr(It.value(), Map.getNumDims(), Context);
    }
    for (auto It : llvm::enumerate(KeptSymbolInputs)) {
      SameArityReplacements[getAffineSymbolExpr(It.index(), Context)] =
          inputExpr(It.value(), Map.getNumDims(), Context);
    }
    SameArityExprs.push_back(UpperExpr.replace(SameArityReplacements));
  }

  AffineMap SameArity = AffineMap::get(Map.getNumDims(), Map.getNumSymbols(),
                                       SameArityExprs, Context);
  if (!proveCandidateUpper(Map, SameArity, Operands, LookupValueBounds))
    return failure();

  AffineMap Result = AffineMap::get(
      KeptDimInputs.size(), KeptSymbolInputs.size(), ResultExprs, Context);
  return AffineBoundResult{Result, std::move(NewOperands),
                           /*RequiresRuntimeMask=*/true};
}

static FailureOr<AffineBoundResult>
computeMaxSemiAffineFloorDivBound(AffineMap Map, ValueRange Operands,
                                  IntegerValueBoundLookup LookupValueBounds) {
  if (Map.getNumInputs() != Operands.size())
    return failure();

  FailureOr<FlatLinearConstraints> Domain =
      buildInputDomain(Map.getNumDims(), Map.getNumSymbols(), Operands,
                       LookupValueBounds);
  if (failed(Domain))
    return failure();

  SmallVector<int64_t, 4> Constants;
  for (AffineExpr Expr : Map.getResults()) {
    FailureOr<int64_t> Max =
        proveSemiAffineFloorDivMax(*Domain, Expr, Map.getNumDims(),
                                   Map.getNumInputs());
    if (failed(Max))
      return failure();
    Constants.push_back(*Max);
  }
  return constantBoundResult(Map, Constants, /*RequiresRuntimeMask=*/true);
}

static LogicalResult
proveTripCountAtMostOne(Value Lower, Value Upper, Value Step,
                        IntegerValueBoundLookup LookupValueBounds) {
  MLIRContext *Context = Lower.getContext();
  AffineExpr SpanMinusStep = getAffineDimExpr(1, Context) -
                             getAffineDimExpr(0, Context) -
                             getAffineDimExpr(2, Context);
  AffineMap Map =
      AffineMap::get(/*dimCount=*/3, /*symbolCount=*/0, SpanMinusStep, Context);
  FailureOr<AffineBoundDomain> BoundDomain =
      buildAffineBoundDomain(Map, ValueRange{Lower, Upper, Step},
                             LookupValueBounds);
  if (failed(BoundDomain) || BoundDomain->FlattenedExprs.size() != 1)
    return failure();

  ArrayRef<int64_t> Expr = BoundDomain->FlattenedExprs.front();
  SmallVector<int64_t, 8> HasMoreThanOneTrip(Expr.begin(), Expr.end());
  HasMoreThanOneTrip.back() -= 1;

  FlatLinearConstraints MaybeViolation = BoundDomain->Domain;
  MaybeViolation.addInequality(HasMoreThanOneTrip);
  return success(MaybeViolation.isIntegerEmpty());
}

FailureOr<AffineBoundResult>
analyzeAffineBound(AffineMap Map, ValueRange Operands,
                   IntegerValueBoundLookup LookupValueBounds) {
  FailureOr<SmallVector<int64_t, 4>> Uniform =
      proveUniformAffineBound(Map, Operands, LookupValueBounds);
  if (succeeded(Uniform))
    return constantBoundResult(Map, *Uniform, /*RequiresRuntimeMask=*/false);

  FailureOr<AffineBoundResult> Max =
      computeMaxAffineBoundExpr(Map, Operands, LookupValueBounds);
  if (succeeded(Max))
    return Max;

  return computeMaxSemiAffineFloorDivBound(Map, Operands, LookupValueBounds);
}

FailureOr<int64_t> analyzeMaxTripCount(Value Lower, Value Upper, Value Step,
                                       IntegerValueBoundLookup LookupValueBounds) {
  std::optional<int64_t> StepValue = constantInteger(Step);
  if (StepValue && *StepValue <= 0)
    return failure();

  MLIRContext *Context = Lower.getContext();
  AffineExpr Span = getAffineDimExpr(1, Context) - getAffineDimExpr(0, Context);
  AffineMap SpanMap =
      AffineMap::get(/*dimCount=*/2, /*symbolCount=*/0, Span, Context);
  FailureOr<AffineBoundDomain> BoundDomain =
      buildAffineBoundDomain(SpanMap, ValueRange{Lower, Upper},
                             LookupValueBounds);
  if (failed(BoundDomain) || BoundDomain->FlattenedExprs.size() != 1) {
    if (succeeded(proveTripCountAtMostOne(Lower, Upper, Step,
                                          LookupValueBounds)))
      return 1;
    return failure();
  }

  ArrayRef<int64_t> Expr = BoundDomain->FlattenedExprs.front();
  FlatLinearConstraints Bounded = BoundDomain->Domain;
  unsigned ExprVar = Bounded.appendVar(presburger::VarKind::Local);
  SmallVector<int64_t, 8> Eq;
  Eq.reserve(Expr.size() + 1);
  for (int64_t Coeff : Expr.drop_back())
    Eq.push_back(-Coeff);
  Eq.push_back(1);
  Eq.push_back(-Expr.back());
  Bounded.addEquality(Eq);

  std::optional<int64_t> MaxSpan =
      Bounded.getConstantBound64(presburger::BoundType::UB, ExprVar);
  if (!MaxSpan) {
    if (succeeded(proveTripCountAtMostOne(Lower, Upper, Step,
                                          LookupValueBounds)))
      return 1;
    return failure();
  }
  if (*MaxSpan <= 0)
    return 0;
  if (!StepValue) {
    if (succeeded(proveTripCountAtMostOne(Lower, Upper, Step,
                                          LookupValueBounds)))
      return 1;
    return failure();
  }
  return llvm::divideCeil(*MaxSpan, *StepValue);
}

} // namespace tile_lift
