#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <variant>
#include <z3++.h>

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

static bool sameShape(Type Ty, ArrayRef<int64_t> Shape) {
  auto Tensor = rankedTensor(Ty);
  return Tensor && llvm::equal(Tensor.getShape(), Shape);
}

static std::optional<int64_t> numElements(ArrayRef<int64_t> Shape) {
  if (Shape.size() < 2)
    return std::nullopt;
  int64_t NumElements = 1;
  for (int64_t Dim : Shape) {
    if (Dim <= 0)
      return std::nullopt;
    NumElements *= Dim;
  }
  return NumElements;
}

static SmallVector<int64_t, 4> removeAxis(ArrayRef<int64_t> Shape,
                                          unsigned Axis) {
  SmallVector<int64_t, 4> Result;
  for (auto It : llvm::enumerate(Shape)) {
    if (It.index() != Axis)
      Result.push_back(It.value());
  }
  return Result;
}

static Type flattenedType(Type Ty) {
  auto Tensor = rankedTensor(Ty);
  if (!Tensor)
    return {};
  std::optional<int64_t> NumElements = numElements(Tensor.getShape());
  if (!NumElements)
    return {};
  return RankedTensorType::get({*NumElements}, Tensor.getElementType());
}

static Type flattenedTypeForShape(Type Ty, ArrayRef<int64_t> Shape) {
  auto Tensor = rankedTensor(Ty);
  if (!Tensor)
    return {};
  std::optional<int64_t> NumElements = numElements(Shape);
  if (!NumElements)
    return {};
  return RankedTensorType::get({*NumElements}, Tensor.getElementType());
}

static bool isZero(ArrayRef<int64_t> Coeffs) {
  return llvm::all_of(Coeffs, [](int64_t Coeff) { return Coeff == 0; });
}

static bool sameCoeffs(ArrayRef<int64_t> Lhs, ArrayRef<int64_t> Rhs) {
  return llvm::equal(Lhs, Rhs);
}

static std::optional<int64_t> constantInteger(Value V) {
  APInt Int;
  if (matchPattern(V, m_ConstantInt(&Int)))
    return Int.getSExtValue();
  return std::nullopt;
}

static SmallVector<unsigned, 4> identityAxes(unsigned Rank) {
  SmallVector<unsigned, 4> Axes;
  for (unsigned I = 0; I < Rank; ++I)
    Axes.push_back(I);
  return Axes;
}

struct LinearForm {
  SmallVector<int64_t, 4> Coeffs;
};

static std::optional<LinearForm> zeroForm(unsigned Rank) {
  LinearForm Form;
  Form.Coeffs.assign(Rank, 0);
  return Form;
}

static std::optional<LinearForm> addForms(const LinearForm &Lhs,
                                          const LinearForm &Rhs) {
  if (Lhs.Coeffs.size() != Rhs.Coeffs.size())
    return std::nullopt;
  LinearForm Result;
  for (auto It : llvm::zip_equal(Lhs.Coeffs, Rhs.Coeffs))
    Result.Coeffs.push_back(std::get<0>(It) + std::get<1>(It));
  return Result;
}

static std::optional<LinearForm> subForms(const LinearForm &Lhs,
                                          const LinearForm &Rhs) {
  if (Lhs.Coeffs.size() != Rhs.Coeffs.size())
    return std::nullopt;
  LinearForm Result;
  for (auto It : llvm::zip_equal(Lhs.Coeffs, Rhs.Coeffs))
    Result.Coeffs.push_back(std::get<0>(It) - std::get<1>(It));
  return Result;
}

static std::optional<LinearForm> scaleForm(const LinearForm &Form,
                                           int64_t Scale) {
  LinearForm Result;
  for (int64_t Coeff : Form.Coeffs)
    Result.Coeffs.push_back(Coeff * Scale);
  return Result;
}

class LinearAnalyzer {
public:
  SmallVector<int64_t, 4> rowMajorCoeffs(ArrayRef<int64_t> Shape) {
    return flattenCoeffsForAxes(Shape, identityAxes(Shape.size()));
  }

  SmallVector<int64_t, 4>
  flattenCoeffsForAxes(ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    SmallVector<int64_t, 4> Expected(Shape.size(), 0);
    int64_t Stride = 1;
    for (unsigned Axis : llvm::reverse(Axes)) {
      Expected[Axis] = Stride;
      Stride *= Shape[Axis];
    }
    return Expected;
  }

  std::optional<LinearForm> form(Value V, unsigned Rank) {
    if (!isa<ShapedType>(V.getType()))
      return zeroForm(Rank);

    if (auto Range = V.getDefiningOp<tile::MakeRangeOp>()) {
      if (Rank != 1)
        return std::nullopt;
      LinearForm Form;
      Form.Coeffs.push_back(1);
      return Form;
    }

    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return zeroForm(Rank);

    if (auto Expand = V.getDefiningOp<tile::ExpandDimsOp>()) {
      SmallVector<int64_t, 4> SrcShape = shape(Expand.getSrc().getType());
      auto Src = form(Expand.getSrc(), SrcShape.size());
      if (!Src || Rank != SrcShape.size() + 1)
        return std::nullopt;

      LinearForm Result;
      unsigned SrcIndex = 0;
      for (unsigned I = 0; I < Rank; ++I) {
        if (I == static_cast<unsigned>(Expand.getAxis())) {
          Result.Coeffs.push_back(0);
          continue;
        }
        Result.Coeffs.push_back(Src->Coeffs[SrcIndex++]);
      }
      return Result;
    }

    if (auto Broadcast = V.getDefiningOp<tile::BroadcastOp>()) {
      SmallVector<int64_t, 4> SrcShape = shape(Broadcast.getSrc().getType());
      auto Src = form(Broadcast.getSrc(), SrcShape.size());
      if (!Src || Rank < SrcShape.size())
        return std::nullopt;

      LinearForm Result;
      Result.Coeffs.assign(Rank, 0);
      unsigned Offset = Rank - SrcShape.size();
      for (unsigned I = 0; I < SrcShape.size(); ++I) {
        if (SrcShape[I] == 1)
          continue;
        Result.Coeffs[I + Offset] = Src->Coeffs[I];
      }
      return Result;
    }

    if (auto Add = V.getDefiningOp<arith::AddIOp>()) {
      auto Lhs = form(Add.getLhs(), Rank);
      auto Rhs = form(Add.getRhs(), Rank);
      if (Lhs && Rhs)
        return addForms(*Lhs, *Rhs);
    }

    if (auto Sub = V.getDefiningOp<arith::SubIOp>()) {
      auto Lhs = form(Sub.getLhs(), Rank);
      auto Rhs = form(Sub.getRhs(), Rank);
      if (Lhs && Rhs)
        return subForms(*Lhs, *Rhs);
    }

    if (auto Mul = V.getDefiningOp<arith::MulIOp>()) {
      auto Lhs = form(Mul.getLhs(), Rank);
      auto Rhs = form(Mul.getRhs(), Rank);
      if (Lhs && Rhs) {
        if (isZero(Lhs->Coeffs)) {
          if (std::optional<int64_t> Scale = splatConstant(Mul.getLhs()))
            return scaleForm(*Rhs, *Scale);
        }
        if (isZero(Rhs->Coeffs)) {
          if (std::optional<int64_t> Scale = splatConstant(Mul.getRhs()))
            return scaleForm(*Lhs, *Scale);
        }
      }
    }

    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
      return form(Cast.getIn(), Rank);
    if (auto Cast = V.getDefiningOp<arith::ExtSIOp>())
      return form(Cast.getIn(), Rank);
    if (auto Cast = V.getDefiningOp<arith::TruncIOp>())
      return form(Cast.getIn(), Rank);

    return std::nullopt;
  }

  bool isRowMajorContiguous(Value Offset) {
    auto Tensor = rankedTensor(Offset.getType());
    return Tensor &&
           isContiguousForAxes(Offset, identityAxes(Tensor.getRank()));
  }

  bool isContiguousForAxes(Value Offset, ArrayRef<unsigned> Axes) {
    auto Tensor = rankedTensor(Offset.getType());
    if (!Tensor || Tensor.getRank() < 2)
      return false;
    auto Form = form(Offset, Tensor.getRank());
    if (!Form)
      return false;
    return Form->Coeffs == flattenCoeffsForAxes(Tensor.getShape(), Axes);
  }

  Value splatScalar(Value V) {
    if (!rankedTensor(V.getType()))
      return V;
    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return Splat.getSrc();
    return {};
  }

  bool isUniformExpr(Value V) {
    if (!rankedTensor(V.getType()))
      return true;

    auto Form = form(V, rankedTensor(V.getType()).getRank());
    return Form && isZero(Form->Coeffs);
  }

  std::optional<Value> rowMajorBase(Value Offset, ArrayRef<int64_t> Shape) {
    return baseForAxes(Offset, Shape, identityAxes(Shape.size()));
  }

  std::optional<Value> baseForAxes(Value Offset, ArrayRef<int64_t> Shape,
                                   ArrayRef<unsigned> Axes) {
    auto Form = form(Offset, Shape.size());
    SmallVector<int64_t, 4> Expected = flattenCoeffsForAxes(Shape, Axes);
    if (!Form || !sameCoeffs(Form->Coeffs, Expected))
      return std::nullopt;

    auto Add = Offset.getDefiningOp<arith::AddIOp>();
    if (!Add)
      return Value();

    auto Lhs = form(Add.getLhs(), Shape.size());
    auto Rhs = form(Add.getRhs(), Shape.size());
    if (!Lhs || !Rhs)
      return std::nullopt;

    if (sameCoeffs(Lhs->Coeffs, Expected) && isZero(Rhs->Coeffs)) {
      std::optional<Value> LhsBase =
          baseForAxes(Add.getLhs(), Shape, Axes);
      if (!LhsBase || *LhsBase)
        return std::nullopt;
      if (!isUniformExpr(Add.getRhs()))
        return std::nullopt;
      return Add.getRhs();
    }
    if (sameCoeffs(Rhs->Coeffs, Expected) && isZero(Lhs->Coeffs)) {
      std::optional<Value> RhsBase =
          baseForAxes(Add.getRhs(), Shape, Axes);
      if (!RhsBase || *RhsBase)
        return std::nullopt;
      if (!isUniformExpr(Add.getLhs()))
        return std::nullopt;
      return Add.getLhs();
    }

    return Value();
  }

private:
  std::optional<int64_t> splatConstant(Value V) {
    if (std::optional<int64_t> Constant = constantInteger(V))
      return Constant;
    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return constantInteger(Splat.getSrc());
    return std::nullopt;
  }
};

static bool hasNoEffects(Operation *Op) {
  if (auto Effects = dyn_cast<MemoryEffectOpInterface>(Op))
    return Effects.hasNoEffect();
  return false;
}

static bool isElementwiseCloneable(Operation *Op) {
  if (!Op || Op->getNumRegions() != 0 || Op->getNumResults() == 0)
    return false;
  if (isa<tile::LoadOp, tile::StoreOp, tile::AddPtrOp, tile::MakePtrOp,
          tile::ReduceOp, tile::DotOp, tile::TransOp, tile::ExtractOp,
          tile::InsertOp, tile::JoinOp, tile::SplitOp>(Op))
    return false;
  if (!hasNoEffects(Op))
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

enum class TileLayoutKind { Context, Flatten };

struct TileLayout {
  TileLayoutKind Kind = TileLayoutKind::Context;
  SmallVector<unsigned, 4> Axes;
};

struct MemoryAddressOwner {
  Operation *Op = nullptr;
};

struct MemoryResultOwner {
  Operation *Op = nullptr;
};

struct OperandUseOwner {
  Operation *Op = nullptr;
  unsigned Operand = 0;
};

using LayoutOwnerKey =
    std::variant<Value, MemoryAddressOwner, MemoryResultOwner, OperandUseOwner>;

struct LayoutCandidate {
  TileLayout Layout;
  int64_t Cost = 0;
};

struct LayoutOwner {
  LayoutOwnerKey Key;
  SmallVector<LayoutCandidate, 2> Candidates;
};

struct LayoutEqualityConstraint {
  unsigned LhsOwner = 0;
  unsigned RhsOwner = 0;
};

struct LayoutConversionEdge {
  unsigned FromOwner = 0;
  unsigned ToOwner = 0;
};

struct OwnerCandidateVariable {
  unsigned Owner = 0;
  unsigned Candidate = 0;
};

struct BinaryIlpModel {
  SmallVector<OwnerCandidateVariable, 64> Variables;
  SmallVector<SmallVector<unsigned, 2>, 64> VariablesForOwner;
};

struct LayoutGraph {
  SmallVector<LayoutOwner, 64> Owners;
  SmallVector<LayoutEqualityConstraint, 64> Equalities;
  SmallVector<LayoutConversionEdge, 64> Conversions;
};

struct OperandLayoutBinding {
  Operation *Op = nullptr;
  unsigned Operand = 0;
  TileLayout Layout;
};

struct FunctionLayoutPlan {
  DenseMap<Value, TileLayout> ValueLayouts;
  DenseMap<Operation *, TileLayout> MemoryAddressLayouts;
  DenseMap<Operation *, TileLayout> MemoryResultLayouts;
  SmallVector<OperandLayoutBinding, 32> OperandLayouts;

  std::optional<TileLayout> lookupMemoryAddress(Operation *Op) const {
    auto It = MemoryAddressLayouts.find(Op);
    if (It == MemoryAddressLayouts.end())
      return std::nullopt;
    return It->second;
  }

  std::optional<TileLayout> lookupOperand(Operation *Op,
                                          unsigned Operand) const {
    for (const OperandLayoutBinding &Binding : OperandLayouts) {
      if (Binding.Op == Op && Binding.Operand == Operand)
        return Binding.Layout;
    }
    return std::nullopt;
  }
};

static bool sameLayout(const TileLayout &Lhs, const TileLayout &Rhs) {
  return Lhs.Kind == Rhs.Kind && llvm::equal(Lhs.Axes, Rhs.Axes);
}

static bool isFlattenLayout(const TileLayout &Layout) {
  return Layout.Kind == TileLayoutKind::Flatten;
}

static SmallVector<SmallVector<unsigned, 4>, 8>
flattenAxisOrders(unsigned Rank) {
  SmallVector<SmallVector<unsigned, 4>, 8> Orders;
  SmallVector<unsigned, 4> Axes = identityAxes(Rank);

  // Keep the first version conservative: small tiles get all coordinate
  // systems, larger-rank tensors keep the existing row-major choice.
  if (Rank > 3) {
    Orders.push_back(Axes);
    return Orders;
  }

  do {
    Orders.push_back(Axes);
  } while (std::next_permutation(Axes.begin(), Axes.end()));
  return Orders;
}

static bool sameOwnerKey(const LayoutOwnerKey &Lhs,
                         const LayoutOwnerKey &Rhs) {
  if (Lhs.index() != Rhs.index())
    return false;
  if (auto *LhsValue = std::get_if<Value>(&Lhs))
    return *LhsValue == std::get<Value>(Rhs);
  if (auto *LhsAddress = std::get_if<MemoryAddressOwner>(&Lhs))
    return LhsAddress->Op == std::get<MemoryAddressOwner>(Rhs).Op;
  if (auto *LhsResult = std::get_if<MemoryResultOwner>(&Lhs))
    return LhsResult->Op == std::get<MemoryResultOwner>(Rhs).Op;
  const OperandUseOwner &LhsUse = std::get<OperandUseOwner>(Lhs);
  const OperandUseOwner &RhsUse = std::get<OperandUseOwner>(Rhs);
  return LhsUse.Op == RhsUse.Op && LhsUse.Operand == RhsUse.Operand;
}

static z3::expr z3Int(z3::context &Context, int64_t Value) {
  return Context.int_val(std::to_string(Value).c_str());
}

static z3::expr z3Indicator(z3::context &Context, const z3::expr &Var) {
  return z3::ite(Var, Context.int_val(1), Context.int_val(0));
}

static std::optional<int64_t> conversionCost(const TileLayout &From,
                                             const TileLayout &To) {
  if (sameLayout(From, To))
    return 0;
  if ((From.Kind == TileLayoutKind::Context &&
       To.Kind == TileLayoutKind::Flatten) ||
      (From.Kind == TileLayoutKind::Flatten &&
       To.Kind == TileLayoutKind::Context))
    return 4;
  return std::nullopt;
}

class LayoutAssigner {
public:
  explicit LayoutAssigner(func::FuncOp Func) : Func(Func) {}

  bool run() {
    LayoutGraph Graph = buildLayoutGraph();
    FunctionLayoutPlan Plan = solveLayoutGraph(Graph);
    return rewriteFunction(Plan);
  }

private:
  func::FuncOp Func;
  DenseMap<Value, Value> Flattened;
  DenseMap<Value, Value> Projected;
  DenseMap<Value, Value> MaskOffsets;
  llvm::SmallPtrSet<Value, 32> DryVisited;
  llvm::SmallPtrSet<Value, 32> DryFlatValues;
  llvm::SmallPtrSet<Value, 32> ProjectDryVisited;
  llvm::SmallPtrSet<Operation *, 32> DeadCandidates;
  llvm::SmallPtrSet<Operation *, 8> DeadRegionCandidates;
  Operation *CurrentScalarCloneRegion = nullptr;
  LinearAnalyzer Linear;

  LayoutGraph buildLayoutGraph() {
    LayoutGraph Graph;
    Func.walk([&](Operation *Op) {
      for (Value Result : Op->getResults())
        addValueOwner(Graph, Result);

      if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
        addMemoryAccessOwner(Graph, MemoryAddressOwner{Op}, Load.getPtr(),
                             /*NeedsRowMajor=*/true);
        addMemoryAccessOwner(Graph, MemoryResultOwner{Op}, Load.getResult(),
                             /*NeedsRowMajor=*/false);
        addEqualityIfPresent(Graph, MemoryAddressOwner{Op},
                             MemoryResultOwner{Op});
        addConversionIfPresent(Graph, MemoryResultOwner{Op}, Load.getResult());
        if (Load.getMask()) {
          addOperandUseOwner(Graph, Op, 1, Load.getMask());
          addConversionIfPresent(Graph, Load.getMask(),
                                 OperandUseOwner{Op, 1});
          addEqualityIfPresent(Graph, MemoryAddressOwner{Op},
                               OperandUseOwner{Op, 1});
        }
        return;
      }

      if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
        addMemoryAccessOwner(Graph, MemoryAddressOwner{Op}, Store.getPtr(),
                             /*NeedsRowMajor=*/true);
        addOperandUseOwner(Graph, Op, 1, Store.getValue());
        addConversionIfPresent(Graph, Store.getValue(), OperandUseOwner{Op, 1});
        addEqualityIfPresent(Graph, MemoryAddressOwner{Op},
                             OperandUseOwner{Op, 1});
        if (Store.getMask()) {
          addOperandUseOwner(Graph, Op, 2, Store.getMask());
          addConversionIfPresent(Graph, Store.getMask(),
                                 OperandUseOwner{Op, 2});
          addEqualityIfPresent(Graph, MemoryAddressOwner{Op},
                               OperandUseOwner{Op, 2});
        }
        return;
      }

      if (!isElementwiseCloneable(Op))
        return;

      for (auto It : llvm::enumerate(Op->getOperands())) {
        Value Operand = It.value();
        if (!rankedTensor(Operand.getType()))
          continue;
        unsigned OperandIndex = static_cast<unsigned>(It.index());
        addOperandUseOwner(Graph, Op, OperandIndex, Operand);
        addConversionIfPresent(Graph, Operand,
                               OperandUseOwner{Op, OperandIndex});
        if (Op->getNumResults() == 1 &&
            rankedTensor(Op->getResult(0).getType()))
          addEqualityIfPresent(Graph, OperandUseOwner{Op, OperandIndex},
                               Op->getResult(0));
      }
    });
    return Graph;
  }

  FunctionLayoutPlan solveLayoutGraph(LayoutGraph &Graph) {
    BinaryIlpModel Model = buildIlpModel(Graph);
    std::optional<SmallVector<unsigned, 64>> ChosenCandidates =
        solveIlp(Graph, Model);

    FunctionLayoutPlan Plan;
    for (auto It : llvm::enumerate(Graph.Owners)) {
      LayoutOwner &Owner = It.value();
      unsigned CandidateIndex =
          ChosenCandidates ? (*ChosenCandidates)[It.index()] : 0;
      TileLayout Layout = Owner.Candidates[CandidateIndex].Layout;
      if (auto *ValueOwner = std::get_if<Value>(&Owner.Key)) {
        Plan.ValueLayouts[*ValueOwner] = Layout;
      } else if (auto *AddressOwner =
                     std::get_if<MemoryAddressOwner>(&Owner.Key)) {
        Plan.MemoryAddressLayouts[AddressOwner->Op] = Layout;
      } else if (auto *ResultOwner =
                     std::get_if<MemoryResultOwner>(&Owner.Key)) {
        Plan.MemoryResultLayouts[ResultOwner->Op] = Layout;
      } else {
        const OperandUseOwner &Use = std::get<OperandUseOwner>(Owner.Key);
        Plan.OperandLayouts.push_back({Use.Op, Use.Operand, Layout});
      }
    }
    return Plan;
  }

  BinaryIlpModel buildIlpModel(LayoutGraph &Graph) {
    BinaryIlpModel Model;
    Model.VariablesForOwner.resize(Graph.Owners.size());

    for (auto OwnerIt : llvm::enumerate(Graph.Owners)) {
      unsigned OwnerIndex = static_cast<unsigned>(OwnerIt.index());
      for (auto CandidateIt : llvm::enumerate(OwnerIt.value().Candidates)) {
        unsigned VariableIndex = Model.Variables.size();
        Model.Variables.push_back(
            {OwnerIndex, static_cast<unsigned>(CandidateIt.index())});
        Model.VariablesForOwner[OwnerIndex].push_back(VariableIndex);
      }
    }

    return Model;
  }

  std::optional<SmallVector<unsigned, 64>> solveIlp(LayoutGraph &Graph,
                                                    BinaryIlpModel &Model) {
    z3::context Context;
    z3::optimize Optimizer(Context);
    z3::expr_vector Variables(Context);

    for (unsigned Index = 0; Index < Model.Variables.size(); ++Index) {
      Variables.push_back(
          Context.bool_const(("layout_" + std::to_string(Index)).c_str()));
    }

    for (ArrayRef<unsigned> OwnerVariables : Model.VariablesForOwner) {
      z3::expr Sum = Context.int_val(0);
      for (unsigned Variable : OwnerVariables)
        Sum = Sum + z3Indicator(Context, Variables[Variable]);
      Optimizer.add(Sum == Context.int_val(1));
    }

    for (const LayoutEqualityConstraint &Equality : Graph.Equalities) {
      for (unsigned LhsVar : Model.VariablesForOwner[Equality.LhsOwner]) {
        const OwnerCandidateVariable &Lhs = Model.Variables[LhsVar];
        const TileLayout &LhsLayout =
            Graph.Owners[Lhs.Owner].Candidates[Lhs.Candidate].Layout;
        for (unsigned RhsVar : Model.VariablesForOwner[Equality.RhsOwner]) {
          const OwnerCandidateVariable &Rhs = Model.Variables[RhsVar];
          const TileLayout &RhsLayout =
              Graph.Owners[Rhs.Owner].Candidates[Rhs.Candidate].Layout;
          if (!sameLayout(LhsLayout, RhsLayout))
            Optimizer.add(z3Indicator(Context, Variables[LhsVar]) +
                              z3Indicator(Context, Variables[RhsVar]) <=
                          Context.int_val(1));
        }
      }
    }

    z3::expr Objective = Context.int_val(0);
    for (auto It : llvm::enumerate(Model.Variables)) {
      const OwnerCandidateVariable &Variable = It.value();
      const LayoutCandidate &Candidate =
          Graph.Owners[Variable.Owner].Candidates[Variable.Candidate];
      Objective =
          Objective + z3Int(Context, Candidate.Cost) *
                          z3Indicator(Context, Variables[It.index()]);
    }

    for (const LayoutConversionEdge &Edge : Graph.Conversions) {
      for (unsigned FromVar : Model.VariablesForOwner[Edge.FromOwner]) {
        const OwnerCandidateVariable &From = Model.Variables[FromVar];
        const TileLayout &FromLayout =
            Graph.Owners[From.Owner].Candidates[From.Candidate].Layout;
        for (unsigned ToVar : Model.VariablesForOwner[Edge.ToOwner]) {
          const OwnerCandidateVariable &To = Model.Variables[ToVar];
          const TileLayout &ToLayout =
              Graph.Owners[To.Owner].Candidates[To.Candidate].Layout;
          std::optional<int64_t> Cost = conversionCost(FromLayout, ToLayout);
          if (!Cost) {
            Optimizer.add(!(Variables[FromVar] && Variables[ToVar]));
            continue;
          }
          Objective =
              Objective +
              z3::ite(Variables[FromVar] && Variables[ToVar],
                      z3Int(Context, *Cost), Context.int_val(0));
        }
      }
    }

    Optimizer.minimize(Objective);
    if (Optimizer.check() != z3::sat)
      return std::nullopt;

    z3::model Solution = Optimizer.get_model();
    SmallVector<unsigned, 64> Chosen(Graph.Owners.size(), 0);
    for (auto OwnerIt : llvm::enumerate(Model.VariablesForOwner)) {
      for (unsigned VariableIndex : OwnerIt.value()) {
        z3::expr Value = Solution.eval(Variables[VariableIndex], true);
        if (Value.is_bool() && Value.bool_value() == Z3_L_TRUE) {
          Chosen[OwnerIt.index()] = Model.Variables[VariableIndex].Candidate;
          break;
        }
      }
    }
    return Chosen;
  }

  bool rewriteFunction(FunctionLayoutPlan &Plan) {
    SmallVector<tile::StoreOp, 16> Stores;
    Func.walk([&](tile::StoreOp Store) { Stores.push_back(Store); });

    bool Changed = false;
    for (tile::StoreOp Store : Stores) {
      if (!Store->getBlock())
        continue;
      std::optional<TileLayout> AddressLayout =
          Plan.lookupMemoryAddress(Store.getOperation());
      std::optional<TileLayout> ValueLayout =
          Plan.lookupOperand(Store.getOperation(), 1);
      if (!AddressLayout || !ValueLayout ||
          !sameLayout(*AddressLayout, *ValueLayout) ||
          !isFlattenLayout(*AddressLayout))
        continue;

      Changed |= rewriteFlattenedStore(Store, AddressLayout->Axes);
    }
    return Changed;
  }

  bool rewriteFlattenedStore(tile::StoreOp Store, ArrayRef<unsigned> Axes) {
    auto PtrTy = rankedTensor(Store.getPtr().getType());
    auto ValueTy = rankedTensor(Store.getValue().getType());
    if (!PtrTy || !ValueTy || PtrTy.getRank() < 2 ||
        !llvm::equal(PtrTy.getShape(), ValueTy.getShape()))
      return false;
    if (Store.getMask() &&
        !sameShape(Store.getMask().getType(), PtrTy.getShape()))
      return false;

    auto StorePtr = Store.getPtr().getDefiningOp<tile::AddPtrOp>();
    if (!StorePtr)
      return false;

    SmallVector<int64_t, 4> Shape(PtrTy.getShape().begin(),
                                  PtrTy.getShape().end());

    Flattened.clear();
    Projected.clear();
    MaskOffsets.clear();
    DryVisited.clear();
    DryFlatValues.clear();
    ProjectDryVisited.clear();
    DeadCandidates.clear();
    DeadRegionCandidates.clear();
    if (Store.getMask())
      MaskOffsets[Store.getMask()] = StorePtr.getOffset();
    if (!canFlattenValue(Store.getPtr(), Shape, Axes) ||
        !canFlattenValue(Store.getValue(), Shape, Axes) ||
        (Store.getMask() && !canFlattenValue(Store.getMask(), Shape, Axes)))
      return false;

    OpBuilder Builder(Store);
    Value FlatPtr = flattenValue(Builder, Store.getPtr(), Shape, Axes);
    Value FlatValue = flattenValue(Builder, Store.getValue(), Shape, Axes);
    Value FlatMask = Store.getMask()
                         ? flattenValue(Builder, Store.getMask(), Shape, Axes)
                         : Value();
    if (!FlatPtr || !FlatValue || (Store.getMask() && !FlatMask))
      return false;

    Builder.create<tile::StoreOp>(Store.getLoc(), FlatPtr, FlatValue, FlatMask,
                                  Store.getCacheAttr(), Store.getEvictAttr(),
                                  Store.getIgnoreCtaAttr());
    Store.erase();
    eraseDeadCandidates();
    eraseDeadRegionCandidates();
    return true;
  }

  void addValueOwner(LayoutGraph &Graph, Value V) {
    auto Tensor = rankedTensor(V.getType());
    if (!Tensor)
      return;
    addOwnerCandidate(Graph, V,
                      TileLayout{TileLayoutKind::Context,
                                 identityAxes(Tensor.getRank())},
                      /*Cost=*/0);
    if (canHaveFlattenCandidate(Tensor)) {
      for (const SmallVector<unsigned, 4> &Axes :
           flattenAxisOrders(Tensor.getRank()))
        addOwnerCandidate(Graph, V, TileLayout{TileLayoutKind::Flatten, Axes},
                          /*Cost=*/1);
    }
  }

  void addOperandUseOwner(LayoutGraph &Graph, Operation *Op, unsigned Operand,
                          Value V) {
    auto Tensor = rankedTensor(V.getType());
    if (!Tensor)
      return;
    LayoutOwnerKey Key = OperandUseOwner{Op, Operand};
    addOwnerCandidate(Graph, Key,
                      TileLayout{TileLayoutKind::Context,
                                 identityAxes(Tensor.getRank())},
                      /*Cost=*/0);
    if (canHaveFlattenCandidate(Tensor)) {
      for (const SmallVector<unsigned, 4> &Axes :
           flattenAxisOrders(Tensor.getRank()))
        addOwnerCandidate(Graph, Key,
                          TileLayout{TileLayoutKind::Flatten, Axes},
                          /*Cost=*/1);
    }
  }

  void addMemoryAccessOwner(LayoutGraph &Graph, LayoutOwnerKey Key, Value Ptr,
                            bool NeedsRowMajor) {
    auto Tensor = rankedTensor(Ptr.getType());
    if (!Tensor)
      return;
    addOwnerCandidate(Graph, Key,
                      TileLayout{TileLayoutKind::Context,
                                 identityAxes(Tensor.getRank())},
                      /*Cost=*/0);
    if (!canHaveFlattenCandidate(Tensor))
      return;
    auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>();
    for (const SmallVector<unsigned, 4> &Axes :
         flattenAxisOrders(Tensor.getRank())) {
      if (!NeedsRowMajor) {
        addOwnerCandidate(Graph, Key,
                          TileLayout{TileLayoutKind::Flatten, Axes},
                          /*Cost=*/0);
        continue;
      }
      if (!AddPtr)
        continue;

      if (Linear.isContiguousForAxes(AddPtr.getOffset(), Axes)) {
        addOwnerCandidate(Graph, Key,
                          TileLayout{TileLayoutKind::Flatten, Axes},
                          /*Cost=*/-16);
        continue;
      }

      int64_t Cost = 8;
      if (std::optional<unsigned> UnitAxis =
              unitStrideAxis(AddPtr.getOffset(), Tensor.getRank())) {
        if (Axes.back() == *UnitAxis)
          Cost = -32;
      }
      addOwnerCandidate(Graph, Key, TileLayout{TileLayoutKind::Flatten, Axes},
                        Cost);
    }
  }

  bool canHaveFlattenCandidate(RankedTensorType Tensor) {
    std::optional<int64_t> Elements = numElements(Tensor.getShape());
    return Tensor.getRank() >= 2 && Elements && *Elements > 0;
  }

  std::optional<unsigned> unitStrideAxis(Value V, unsigned Rank) {
    if (auto Form = Linear.form(V, Rank)) {
      for (auto It : llvm::enumerate(Form->Coeffs)) {
        if (It.value() == 1)
          return static_cast<unsigned>(It.index());
      }
      return std::nullopt;
    }

    if (auto Add = V.getDefiningOp<arith::AddIOp>()) {
      if (std::optional<unsigned> Axis = unitStrideAxis(Add.getLhs(), Rank))
        return Axis;
      return unitStrideAxis(Add.getRhs(), Rank);
    }
    if (auto Sub = V.getDefiningOp<arith::SubIOp>())
      return unitStrideAxis(Sub.getLhs(), Rank);
    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
      return unitStrideAxis(Cast.getIn(), Rank);
    if (auto Cast = V.getDefiningOp<arith::ExtSIOp>())
      return unitStrideAxis(Cast.getIn(), Rank);
    if (auto Cast = V.getDefiningOp<arith::TruncIOp>())
      return unitStrideAxis(Cast.getIn(), Rank);
    return std::nullopt;
  }

  void addOwnerCandidate(LayoutGraph &Graph, LayoutOwnerKey Key,
                         TileLayout Layout, int64_t Cost) {
    for (LayoutOwner &Owner : Graph.Owners) {
      if (!sameOwnerKey(Owner.Key, Key))
        continue;
      for (LayoutCandidate &Candidate : Owner.Candidates) {
        if (sameLayout(Candidate.Layout, Layout)) {
          Candidate.Cost = std::min(Candidate.Cost, Cost);
          return;
        }
      }
      Owner.Candidates.push_back({std::move(Layout), Cost});
      return;
    }
    SmallVector<LayoutCandidate, 2> Candidates;
    Candidates.push_back({std::move(Layout), Cost});
    Graph.Owners.push_back({std::move(Key), std::move(Candidates)});
  }

  std::optional<unsigned> findOwner(LayoutGraph &Graph,
                                    const LayoutOwnerKey &Key) {
    for (auto It : llvm::enumerate(Graph.Owners)) {
      if (sameOwnerKey(It.value().Key, Key))
        return It.index();
    }
    return std::nullopt;
  }

  void addEqualityIfPresent(LayoutGraph &Graph, LayoutOwnerKey Lhs,
                            LayoutOwnerKey Rhs) {
    std::optional<unsigned> LhsOwner = findOwner(Graph, Lhs);
    std::optional<unsigned> RhsOwner = findOwner(Graph, Rhs);
    if (!LhsOwner || !RhsOwner || *LhsOwner == *RhsOwner)
      return;
    Graph.Equalities.push_back({*LhsOwner, *RhsOwner});
  }

  void addConversionIfPresent(LayoutGraph &Graph, LayoutOwnerKey From,
                              LayoutOwnerKey To) {
    std::optional<unsigned> FromOwner = findOwner(Graph, From);
    std::optional<unsigned> ToOwner = findOwner(Graph, To);
    if (!FromOwner || !ToOwner || *FromOwner == *ToOwner)
      return;
    Graph.Conversions.push_back({*FromOwner, *ToOwner});
  }

  bool canFlattenValue(Value V, ArrayRef<int64_t> Shape,
                       ArrayRef<unsigned> Axes) {
    if (!V)
      return true;
    if (DryFlatValues.contains(V))
      return true;
    if (!DryVisited.insert(V).second)
      return true;

    auto Tensor = rankedTensor(V.getType());
    if (!Tensor)
      return true;
    if (!llvm::equal(Tensor.getShape(), Shape))
      return false;

    if (auto AddPtr = V.getDefiningOp<tile::AddPtrOp>()) {
      return (!rankedTensor(AddPtr.getPtr().getType()) ||
              canFlattenValue(AddPtr.getPtr(), Shape, Axes)) &&
             canFlattenOffset(AddPtr.getOffset(), Shape, Axes);
    }

    if (auto Load = V.getDefiningOp<tile::LoadOp>()) {
      if (Load.getOther())
        return false;
      if (Load.getMask()) {
        auto LoadPtr = Load.getPtr().getDefiningOp<tile::AddPtrOp>();
        if (!LoadPtr)
          return false;
        MaskOffsets[Load.getMask()] = LoadPtr.getOffset();
      }
      return canFlattenValue(Load.getPtr(), Shape, Axes) &&
             (!Load.getMask() || canFlattenValue(Load.getMask(), Shape, Axes));
    }

    if (auto Mask = V.getDefiningOp<tile::MaskOp>())
      return canBuildFlatMask(Mask, Shape, Axes) ||
             canCloneFlatMask(Mask, Shape, Axes);

    if (auto Broadcast = V.getDefiningOp<tile::BroadcastOp>())
      return canFlattenBroadcast(Broadcast, Shape, Axes);

    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return canMaterializeScalar(Splat.getSrc());

    if (Linear.isContiguousForAxes(V, Axes))
      return canBuildFlatOffset(V, Shape, Axes);

    Operation *Def = V.getDefiningOp();
    if (auto For = dyn_cast_or_null<affine::AffineForOp>(Def))
      return canFlattenAffineFor(For, V, Shape, Axes);
    if (Def && Def->getNumRegions() != 0)
      return false;
    if (!Def || !isElementwiseCloneable(Def))
      return false;

    for (Value Operand : Def->getOperands()) {
      if (rankedTensor(Operand.getType()) &&
          !canFlattenValue(Operand, Shape, Axes))
        return false;
    }
    for (Type Ty : Def->getResultTypes()) {
      if (rankedTensor(Ty) && !sameShape(Ty, Shape))
        return false;
    }
    return true;
  }

  Value flattenValue(OpBuilder &Builder, Value V, ArrayRef<int64_t> Shape,
                     ArrayRef<unsigned> Axes) {
    if (!V)
      return {};
    auto It = Flattened.find(V);
    if (It != Flattened.end())
      return It->second;

    auto Tensor = rankedTensor(V.getType());
    if (!Tensor)
      return V;
    if (!llvm::equal(Tensor.getShape(), Shape))
      return {};

    Value Result;
    if (auto AddPtr = V.getDefiningOp<tile::AddPtrOp>()) {
      Value Ptr = flattenPointerLike(Builder, AddPtr.getPtr(), Shape, Axes);
      Value Offset = flattenOffset(Builder, AddPtr.getOffset(), Shape, Axes);
      if (!Ptr || !Offset)
        return {};
      Type ResultTy = flattenedType(AddPtr.getResult().getType());
      Result = Builder.create<tile::AddPtrOp>(AddPtr.getLoc(), ResultTy, Ptr,
                                              Offset);
      DeadCandidates.insert(AddPtr.getOperation());
    } else if (auto Load = V.getDefiningOp<tile::LoadOp>()) {
      if (Load.getOther())
        return {};
      if (Load.getMask()) {
        if (auto LoadPtr = Load.getPtr().getDefiningOp<tile::AddPtrOp>())
          MaskOffsets[Load.getMask()] = LoadPtr.getOffset();
      }
      Value Ptr = flattenValue(Builder, Load.getPtr(), Shape, Axes);
      Value Mask = Load.getMask()
                       ? flattenValue(Builder, Load.getMask(), Shape, Axes)
                       : Value();
      if (!Ptr || (Load.getMask() && !Mask))
        return {};
      Type ResultTy = flattenedType(Load.getResult().getType());
      Result =
          Builder
              .create<tile::LoadOp>(Load.getLoc(), ResultTy, Ptr, Mask, Value(),
                                    Load.getCacheAttr(), Load.getEvictAttr(),
                                    Load.getIsVolatileAttr())
              .getResult();
      DeadCandidates.insert(Load.getOperation());
    } else if (auto Broadcast = V.getDefiningOp<tile::BroadcastOp>()) {
      Result = flattenBroadcast(Builder, Broadcast, Shape, Axes);
      if (!Result)
        return {};
      DeadCandidates.insert(Broadcast.getOperation());
    } else if (Operation *Def = V.getDefiningOp();
               Def && isElementwiseCloneable(Def)) {
      Result = cloneElementwise(Builder, Def, V, Shape, Axes);
      if (!Result)
        return {};
      DeadCandidates.insert(Def);
    } else if (auto For = V.getDefiningOp<affine::AffineForOp>()) {
      Result = flattenAffineFor(Builder, For, V, Shape, Axes);
      if (!Result)
        return {};
    } else if (auto Mask = V.getDefiningOp<tile::MaskOp>()) {
      Result = canBuildFlatMask(Mask, Shape, Axes)
                   ? buildFlatMask(Builder, Mask, Shape, Axes)
                   : cloneFlatMask(Builder, Mask, Shape, Axes);
      if (!Result)
        return {};
    } else if (auto Splat = V.getDefiningOp<tile::SplatOp>()) {
      Result = buildFlatSplat(Builder, Splat, Shape);
    } else if (Linear.isContiguousForAxes(V, Axes)) {
      Result = buildFlatOffset(Builder, V, Shape, Axes);
    } else {
      return {};
    }

    Flattened[V] = Result;
    return Result;
  }

  bool loopBodyHasOnlyCloneableEffects(affine::AffineForOp For) {
    bool Ok = true;
    For.walk([&](Operation *Op) {
      if (Op == For.getOperation() || isa<affine::AffineYieldOp>(Op))
        return;
      if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
        if (Load.getIsVolatile())
          Ok = false;
        return;
      }
      if (isa<affine::AffineForOp>(Op))
        return;
      if (auto Effects = dyn_cast<MemoryEffectOpInterface>(Op)) {
        if (!Effects.hasNoEffect())
          Ok = false;
        return;
      }
      if (Op->getNumRegions() != 0)
        Ok = false;
    });
    return Ok;
  }

  bool canFlattenAffineFor(affine::AffineForOp For, Value ResultValue,
                           ArrayRef<int64_t> Shape,
                           ArrayRef<unsigned> Axes) {
    if (!loopBodyHasOnlyCloneableEffects(For))
      return false;
    if (For.getNumResults() != For.getInits().size() ||
        For.getRegionIterArgs().size() != For.getInits().size())
      return false;

    auto Result = dyn_cast<OpResult>(ResultValue);
    if (!Result || Result.getOwner() != For.getOperation())
      return false;

    for (Value Init : For.getInits()) {
      auto Tensor = rankedTensor(Init.getType());
      if (!Tensor || !llvm::equal(Tensor.getShape(), Shape))
        return false;
      if (!canFlattenValue(Init, Shape, Axes))
        return false;
    }

    auto Yield = dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
    if (!Yield || Yield.getNumOperands() != For.getNumResults())
      return false;

    SmallVector<Value, 4> Added;
    for (BlockArgument Arg : For.getRegionIterArgs()) {
      DryFlatValues.insert(Arg);
      Added.push_back(Arg);
    }

    Operation *SavedScalarCloneRegion = CurrentScalarCloneRegion;
    CurrentScalarCloneRegion = For.getOperation();
    bool Ok = true;
    for (Value Yielded : Yield.getOperands()) {
      auto Tensor = rankedTensor(Yielded.getType());
      if (!Tensor || !llvm::equal(Tensor.getShape(), Shape) ||
          !canFlattenValue(Yielded, Shape, Axes)) {
        Ok = false;
        break;
      }
    }
    CurrentScalarCloneRegion = SavedScalarCloneRegion;

    for (Value Arg : Added)
      DryFlatValues.erase(Arg);
    return Ok;
  }

  Value flattenAffineFor(OpBuilder &Builder, affine::AffineForOp For,
                         Value ResultValue, ArrayRef<int64_t> Shape,
                         ArrayRef<unsigned> Axes) {
    SmallVector<Value, 4> Inits;
    for (Value Init : For.getInits()) {
      Value FlatInit = flattenValue(Builder, Init, Shape, Axes);
      if (!FlatInit)
        return {};
      Inits.push_back(FlatInit);
    }

    SmallVector<Value, 4> LowerOperands;
    for (Value Operand : For.getLowerBoundOperands())
      LowerOperands.push_back(remapScalar(Operand));
    SmallVector<Value, 4> UpperOperands;
    for (Value Operand : For.getUpperBoundOperands())
      UpperOperands.push_back(remapScalar(Operand));

    auto NewFor = Builder.create<affine::AffineForOp>(
        For.getLoc(), LowerOperands, For.getLowerBoundMap(), UpperOperands,
        For.getUpperBoundMap(), For.getStep(), Inits);

    DenseMap<Value, Value> SavedFlattened = Flattened;
    Flattened[For.getInductionVar()] = NewFor.getInductionVar();
    for (auto It :
         llvm::zip_equal(For.getRegionIterArgs(), NewFor.getRegionIterArgs()))
      Flattened[std::get<0>(It)] = std::get<1>(It);

    SmallVector<Value, 4> YieldValues;
    auto Yield = cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
    {
      OpBuilder::InsertionGuard Guard(Builder);
      Builder.setInsertionPointToEnd(NewFor.getBody());
      Operation *SavedScalarCloneRegion = CurrentScalarCloneRegion;
      CurrentScalarCloneRegion = For.getOperation();
      for (Value Yielded : Yield.getOperands()) {
        Value FlatYield = flattenValue(Builder, Yielded, Shape, Axes);
        if (!FlatYield) {
          CurrentScalarCloneRegion = SavedScalarCloneRegion;
          Flattened = std::move(SavedFlattened);
          NewFor.erase();
          return {};
        }
        YieldValues.push_back(FlatYield);
      }
      CurrentScalarCloneRegion = SavedScalarCloneRegion;
      Builder.create<affine::AffineYieldOp>(Yield.getLoc(), YieldValues);
    }

    Flattened = std::move(SavedFlattened);
    for (auto It : llvm::zip_equal(For.getResults(), NewFor.getResults()))
      Flattened[std::get<0>(It)] = std::get<1>(It);
    DeadRegionCandidates.insert(For.getOperation());
    return Flattened.lookup(ResultValue);
  }

  Value decomposeBroadcastSource(Value Source, ArrayRef<int64_t> TargetShape,
                                 std::optional<unsigned> &Axis) {
    auto SourceTensor = rankedTensor(Source.getType());
    if (!SourceTensor ||
        SourceTensor.getRank() != static_cast<int64_t>(TargetShape.size()))
      return {};

    for (auto It : llvm::enumerate(SourceTensor.getShape())) {
      int64_t Dim = It.value();
      int64_t TargetDim = TargetShape[It.index()];
      if (Dim == 1)
        continue;
      if (Dim != TargetDim || Axis)
        return {};
      Axis = static_cast<unsigned>(It.index());
    }
    if (!Axis)
      return {};

    Value Root = Source;
    while (auto Expand = Root.getDefiningOp<tile::ExpandDimsOp>())
      Root = Expand.getSrc();
    if (!Root.getDefiningOp<tile::MakeRangeOp>())
      return {};
    return Root;
  }

  bool canFlattenBroadcast(tile::BroadcastOp Broadcast, ArrayRef<int64_t> Shape,
                           ArrayRef<unsigned> Axes) {
    std::optional<unsigned> Axis;
    Value Root = decomposeBroadcastSource(Broadcast.getSrc(), Shape, Axis);
    return Root && Axis.has_value();
  }

  Value flattenBroadcast(OpBuilder &Builder, tile::BroadcastOp Broadcast,
                         ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    std::optional<unsigned> Axis;
    Value Root = decomposeBroadcastSource(Broadcast.getSrc(), Shape, Axis);
    if (!Root || !Axis)
      return {};
    Location Loc = Broadcast.getLoc();
    auto Tensor = rankedTensor(Broadcast.getResult().getType());
    if (!Tensor)
      return {};
    Type ResultTy = flattenedType(Broadcast.getResult().getType());
    if (!ResultTy)
      return {};
    Value Coord =
        buildFlatCoordinate(Builder, Loc, ResultTy, Shape, Axes, *Axis);
    if (!Coord)
      return {};
    if (auto Range = Root.getDefiningOp<tile::MakeRangeOp>()) {
      if (Range.getStart() != 0) {
        Value StartSplat =
            buildIntegerSplat(Builder, Loc, Coord.getType(), Range.getStart());
        if (!StartSplat)
          return {};
        Coord = Builder.create<arith::AddIOp>(Loc, Coord, StartSplat);
      }
      return Coord;
    }
    return Coord;
  }

  bool canProjectValue(Value V, ArrayRef<int64_t> TargetShape,
                       unsigned RemovedAxis, ArrayRef<unsigned> Axes) {
    if (!V)
      return true;
    if (!ProjectDryVisited.insert(V).second)
      return true;

    auto Tensor = rankedTensor(V.getType());
    if (!Tensor)
      return true;
    if (!llvm::equal(Tensor.getShape(), removeAxis(TargetShape, RemovedAxis)))
      return false;

    if (V.getDefiningOp<tile::MakeRangeOp>())
      return Tensor.getRank() == 1;

    if (auto AddPtr = V.getDefiningOp<tile::AddPtrOp>()) {
      return (!rankedTensor(AddPtr.getPtr().getType()) ||
              canProjectValue(AddPtr.getPtr(), TargetShape, RemovedAxis,
                              Axes)) &&
             canProjectValue(AddPtr.getOffset(), TargetShape, RemovedAxis,
                             Axes);
    }

    if (auto Load = V.getDefiningOp<tile::LoadOp>()) {
      if (Load.getOther())
        return false;
      return canProjectValue(Load.getPtr(), TargetShape, RemovedAxis, Axes) &&
             (!Load.getMask() ||
              canProjectValue(Load.getMask(), TargetShape, RemovedAxis, Axes));
    }

    if (auto Mask = V.getDefiningOp<tile::MaskOp>()) {
      for (Value Input : Mask.getInputs()) {
        if (rankedTensor(Input.getType()) &&
            !canProjectValue(Input, TargetShape, RemovedAxis, Axes))
          return false;
      }
      return true;
    }

    if (V.getDefiningOp<tile::SplatOp>())
      return true;

    Operation *Def = V.getDefiningOp();
    if (!Def || !isElementwiseCloneable(Def))
      return false;
    for (Value Operand : Def->getOperands()) {
      if (rankedTensor(Operand.getType()) &&
          !canProjectValue(Operand, TargetShape, RemovedAxis, Axes))
        return false;
    }
    for (Type Ty : Def->getResultTypes()) {
      if (rankedTensor(Ty) &&
          !sameShape(Ty, removeAxis(TargetShape, RemovedAxis)))
        return false;
    }
    return true;
  }

  Value projectValue(OpBuilder &Builder, Value V, ArrayRef<int64_t> TargetShape,
                     unsigned RemovedAxis, ArrayRef<unsigned> Axes) {
    if (!V)
      return {};
    auto It = Projected.find(V);
    if (It != Projected.end())
      return It->second;

    auto Tensor = rankedTensor(V.getType());
    if (!Tensor)
      return V;
    SmallVector<int64_t, 4> SourceShape = removeAxis(TargetShape, RemovedAxis);
    if (!llvm::equal(Tensor.getShape(), SourceShape))
      return {};

    Value Result;
    if (auto Range = V.getDefiningOp<tile::MakeRangeOp>()) {
      Result =
          buildProjectedRange(Builder, Range, TargetShape, RemovedAxis, Axes);
    } else if (auto AddPtr = V.getDefiningOp<tile::AddPtrOp>()) {
      Value Ptr = projectPointerLike(Builder, AddPtr.getPtr(), TargetShape,
                                     RemovedAxis, Axes);
      Value Offset =
          projectValue(Builder, AddPtr.getOffset(), TargetShape, RemovedAxis,
                       Axes);
      if (!Ptr || !Offset)
        return {};
      Type ResultTy =
          flattenedTypeForShape(AddPtr.getResult().getType(), TargetShape);
      Result = Builder.create<tile::AddPtrOp>(AddPtr.getLoc(), ResultTy, Ptr,
                                              Offset);
      DeadCandidates.insert(AddPtr.getOperation());
    } else if (auto Load = V.getDefiningOp<tile::LoadOp>()) {
      if (Load.getOther())
        return {};
      Value Ptr =
          projectValue(Builder, Load.getPtr(), TargetShape, RemovedAxis, Axes);
      Value Mask = Load.getMask() ? projectValue(Builder, Load.getMask(),
                                                 TargetShape, RemovedAxis,
                                                 Axes)
                                  : Value();
      if (!Ptr || (Load.getMask() && !Mask))
        return {};
      Type ResultTy =
          flattenedTypeForShape(Load.getResult().getType(), TargetShape);
      Result =
          Builder
              .create<tile::LoadOp>(Load.getLoc(), ResultTy, Ptr, Mask, Value(),
                                    Load.getCacheAttr(), Load.getEvictAttr(),
                                    Load.getIsVolatileAttr())
              .getResult();
      DeadCandidates.insert(Load.getOperation());
    } else if (auto Mask = V.getDefiningOp<tile::MaskOp>()) {
      SmallVector<Value, 4> Inputs;
      for (Value Input : Mask.getInputs()) {
        Value ProjectedInput =
            projectValue(Builder, Input, TargetShape, RemovedAxis, Axes);
        if (!ProjectedInput)
          return {};
        Inputs.push_back(ProjectedInput);
      }
      Type ResultTy = RankedTensorType::get({*numElements(TargetShape)},
                                            Builder.getI1Type());
      Result = Builder
                   .create<tile::MaskOp>(Mask.getLoc(), ResultTy,
                                         Mask.getPredicateAttr(), Inputs)
                   .getResult();
    } else if (auto Splat = V.getDefiningOp<tile::SplatOp>()) {
      Type ResultTy =
          flattenedTypeForShape(Splat.getResult().getType(), TargetShape);
      if (!ResultTy)
        return {};
      Result = Builder.create<tile::SplatOp>(Splat.getLoc(), ResultTy,
                                             Splat.getSrc());
    } else if (Operation *Def = V.getDefiningOp();
               Def && isElementwiseCloneable(Def)) {
      Result =
          cloneProjectedElementwise(Builder, Def, V, TargetShape, RemovedAxis,
                                    Axes);
      if (!Result)
        return {};
      DeadCandidates.insert(Def);
    } else {
      return {};
    }

    Projected[V] = Result;
    return Result;
  }

  Value projectPointerLike(OpBuilder &Builder, Value V,
                           ArrayRef<int64_t> TargetShape,
                           unsigned RemovedAxis, ArrayRef<unsigned> Axes) {
    if (!rankedTensor(V.getType()))
      return V;
    return projectValue(Builder, V, TargetShape, RemovedAxis, Axes);
  }

  Value buildProjectedRange(OpBuilder &Builder, tile::MakeRangeOp Range,
                            ArrayRef<int64_t> TargetShape, unsigned RemovedAxis,
                            ArrayRef<unsigned> Axes) {
    std::optional<int64_t> Num = numElements(TargetShape);
    if (!Num || *Num > std::numeric_limits<int32_t>::max())
      return {};
    auto Tensor = rankedTensor(Range.getResult().getType());
    if (!Tensor || Tensor.getRank() != 1)
      return {};

    Type ResultTy = RankedTensorType::get({*Num}, Tensor.getElementType());
    Location Loc = Range.getLoc();
    SmallVector<int64_t, 4> SourceShape = removeAxis(TargetShape, RemovedAxis);
    if (SourceShape.size() != 1)
      return {};

    std::optional<unsigned> SourceAxis;
    for (unsigned Axis = 0; Axis < TargetShape.size(); ++Axis) {
      if (Axis != RemovedAxis) {
        SourceAxis = Axis;
        break;
      }
    }
    if (!SourceAxis)
      return {};

    Value Coord =
        buildFlatCoordinate(Builder, Loc, ResultTy, TargetShape, Axes,
                            *SourceAxis);
    if (!Coord)
      return {};

    if (Range.getStart() != 0) {
      Value StartSplat =
          buildIntegerSplat(Builder, Loc, ResultTy, Range.getStart());
      if (!StartSplat)
        return {};
      Coord = Builder.create<arith::AddIOp>(Loc, Coord, StartSplat);
    }
    return Coord;
  }

  Value buildFlatCoordinate(OpBuilder &Builder, Location Loc, Type ResultTy,
                            ArrayRef<int64_t> Shape,
                            ArrayRef<unsigned> Axes, unsigned TargetAxis) {
    auto Num = numElements(Shape);
    if (!Num || *Num > std::numeric_limits<int32_t>::max())
      return {};

    auto AxisIt = llvm::find(Axes, TargetAxis);
    if (AxisIt == Axes.end())
      return {};
    unsigned AxisPos = static_cast<unsigned>(AxisIt - Axes.begin());

    Value Coord = Builder.create<tile::MakeRangeOp>(
        Loc, ResultTy, Builder.getI32IntegerAttr(0),
        Builder.getI32IntegerAttr(static_cast<int32_t>(*Num)));

    int64_t Stride = 1;
    for (unsigned I = AxisPos + 1; I < Axes.size(); ++I)
      Stride *= Shape[Axes[I]];
    if (Stride != 1) {
      if (llvm::isPowerOf2_64(Stride)) {
        Value Shift =
            buildIntegerSplat(Builder, Loc, ResultTy, llvm::Log2_64(Stride));
        if (!Shift)
          return {};
        Coord = Builder.create<arith::ShRUIOp>(Loc, Coord, Shift);
      } else {
        Value StrideSplat = buildIntegerSplat(Builder, Loc, ResultTy, Stride);
        if (!StrideSplat)
          return {};
        Coord = Builder.create<arith::DivSIOp>(Loc, Coord, StrideSplat);
      }
    }

    if (AxisPos != 0) {
      int64_t Dim = Shape[TargetAxis];
      if (llvm::isPowerOf2_64(Dim)) {
        Value MaskSplat = buildIntegerSplat(Builder, Loc, ResultTy, Dim - 1);
        if (!MaskSplat)
          return {};
        Coord = Builder.create<arith::AndIOp>(Loc, Coord, MaskSplat);
      } else {
        Value DimSplat =
            buildIntegerSplat(Builder, Loc, ResultTy, Shape[TargetAxis]);
        if (!DimSplat)
          return {};
        Coord = Builder.create<arith::RemSIOp>(Loc, Coord, DimSplat);
      }
    }
    return Coord;
  }

  Value buildIntegerSplat(OpBuilder &Builder, Location Loc, Type TensorTy,
                          int64_t IntegerValue) {
    auto Tensor = rankedTensor(TensorTy);
    if (!Tensor)
      return {};
    Type ElementTy = Tensor.getElementType();
    Value Scalar;
    if (ElementTy.isIndex()) {
      Scalar = Builder.create<arith::ConstantIndexOp>(Loc, IntegerValue);
    } else if (auto IntTy = dyn_cast<IntegerType>(ElementTy)) {
      Scalar = Builder.create<arith::ConstantIntOp>(Loc, IntegerValue,
                                                    IntTy.getWidth());
    } else {
      return {};
    }
    return Builder.create<tile::SplatOp>(Loc, TensorTy, Scalar).getResult();
  }

  Value cloneProjectedElementwise(OpBuilder &Builder, Operation *Def,
                                  Value ResultValue,
                                  ArrayRef<int64_t> TargetShape,
                                  unsigned RemovedAxis,
                                  ArrayRef<unsigned> Axes) {
    SmallVector<Value, 4> Operands;
    for (Value Operand : Def->getOperands()) {
      if (rankedTensor(Operand.getType())) {
        Value ProjectedOperand =
            projectValue(Builder, Operand, TargetShape, RemovedAxis, Axes);
        if (!ProjectedOperand)
          return {};
        Operands.push_back(ProjectedOperand);
      } else {
        Operands.push_back(Operand);
      }
    }

    SmallVector<int64_t, 4> SourceShape = removeAxis(TargetShape, RemovedAxis);
    SmallVector<Type, 2> ResultTypes;
    for (Type Ty : Def->getResultTypes()) {
      if (rankedTensor(Ty)) {
        if (!sameShape(Ty, SourceShape))
          return {};
        Type FlatTy = flattenedTypeForShape(Ty, TargetShape);
        if (!FlatTy)
          return {};
        ResultTypes.push_back(FlatTy);
      } else {
        ResultTypes.push_back(Ty);
      }
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(Operands);
    State.addTypes(ResultTypes);
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    for (auto It : llvm::zip_equal(Def->getResults(), NewOp->getResults()))
      Projected[std::get<0>(It)] = std::get<1>(It);
    return Projected.lookup(ResultValue);
  }

  Value flattenPointerLike(OpBuilder &Builder, Value V,
                           ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    if (!rankedTensor(V.getType()))
      return V;
    return {};
  }

  Value buildFlatSplat(OpBuilder &Builder, tile::SplatOp Splat,
                       ArrayRef<int64_t> Shape) {
    Type ResultTy = flattenedType(Splat.getResult().getType());
    if (!ResultTy)
      return {};
    Value Scalar = materializeScalar(Builder, Splat.getSrc());
    if (!Scalar)
      return {};
    return Builder.create<tile::SplatOp>(Splat.getLoc(), ResultTy, Scalar);
  }

  Value remapScalar(Value V) {
    auto It = Flattened.find(V);
    if (It != Flattened.end())
      return It->second;
    return V;
  }

  bool isInCurrentScalarCloneRegion(Operation *Op) {
    return CurrentScalarCloneRegion && Op &&
           CurrentScalarCloneRegion->isProperAncestor(Op);
  }

  bool canMaterializeScalar(Value V) {
    if (rankedTensor(V.getType()))
      return false;
    if (Flattened.contains(V))
      return true;

    Operation *Def = V.getDefiningOp();
    if (!Def)
      return true;
    if (Def->getNumResults() != 1 || rankedTensor(Def->getResult(0).getType()))
      return !isInCurrentScalarCloneRegion(Def);

    if (auto Load = dyn_cast<tile::LoadOp>(Def)) {
      if (Load.getIsVolatile())
        return !isInCurrentScalarCloneRegion(Def);
      return canMaterializeScalar(Load.getPtr()) &&
             (!Load.getMask() || canMaterializeScalar(Load.getMask())) &&
             (!Load.getOther() || canMaterializeScalar(Load.getOther()));
    }

    if (auto AddPtr = dyn_cast<tile::AddPtrOp>(Def))
      return canMaterializeScalar(AddPtr.getPtr()) &&
             canMaterializeScalar(AddPtr.getOffset());

    StringRef Dialect = Def->getName().getDialectNamespace();
    bool Cloneable =
        isa<arith::ConstantOp>(Def) ||
        ((Dialect == arith::ArithDialect::getDialectNamespace() ||
          Dialect == math::MathDialect::getDialectNamespace()) &&
         hasNoEffects(Def));
    if (!Cloneable)
      return !isInCurrentScalarCloneRegion(Def);

    for (Value Operand : Def->getOperands()) {
      if (!canMaterializeScalar(Operand))
        return false;
    }
    return true;
  }

  Value materializeScalar(OpBuilder &Builder, Value V) {
    if (rankedTensor(V.getType()))
      return {};
    if (Value Mapped = remapScalar(V); Mapped != V)
      return Mapped;

    Operation *Def = V.getDefiningOp();
    if (!Def)
      return V;
    if (Def->getNumResults() != 1 || rankedTensor(Def->getResult(0).getType()))
      return V;

    if (auto AddPtr = dyn_cast<tile::AddPtrOp>(Def)) {
      Value Ptr = materializeScalar(Builder, AddPtr.getPtr());
      Value Offset = materializeScalar(Builder, AddPtr.getOffset());
      if (!Ptr || !Offset)
        return {};
      if (!isInCurrentScalarCloneRegion(Def) && Ptr == AddPtr.getPtr() &&
          Offset == AddPtr.getOffset())
        return V;
      auto NewAddPtr = Builder.create<tile::AddPtrOp>(
          AddPtr.getLoc(), AddPtr.getResult().getType(), Ptr, Offset);
      Flattened[V] = NewAddPtr.getResult();
      return NewAddPtr.getResult();
    }

    if (auto Load = dyn_cast<tile::LoadOp>(Def)) {
      if (Load.getIsVolatile())
        return isInCurrentScalarCloneRegion(Def) ? Value() : V;
      Value Ptr = materializeScalar(Builder, Load.getPtr());
      Value Mask = Load.getMask() ? materializeScalar(Builder, Load.getMask())
                                  : Value();
      Value Other = Load.getOther() ? materializeScalar(Builder, Load.getOther())
                                    : Value();
      if (!Ptr || (Load.getMask() && !Mask) || (Load.getOther() && !Other))
        return {};
      if (!isInCurrentScalarCloneRegion(Def) && Ptr == Load.getPtr() &&
          (!Load.getMask() || Mask == Load.getMask()) &&
          (!Load.getOther() || Other == Load.getOther()))
        return V;
      auto NewLoad = Builder.create<tile::LoadOp>(
          Load.getLoc(), Load.getResult().getType(), Ptr, Mask, Other,
          Load.getCacheAttr(), Load.getEvictAttr(), Load.getIsVolatileAttr());
      Flattened[V] = NewLoad.getResult();
      return NewLoad.getResult();
    }

    StringRef Dialect = Def->getName().getDialectNamespace();
    bool Cloneable =
        isa<arith::ConstantOp>(Def) ||
        ((Dialect == arith::ArithDialect::getDialectNamespace() ||
          Dialect == math::MathDialect::getDialectNamespace()) &&
         hasNoEffects(Def));
    if (!Cloneable)
      return isInCurrentScalarCloneRegion(Def) ? Value() : V;

    SmallVector<Value, 4> Operands;
    for (Value Operand : Def->getOperands()) {
      Value Materialized = materializeScalar(Builder, Operand);
      if (!Materialized)
        return {};
      Operands.push_back(Materialized);
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(Operands);
    State.addTypes(Def->getResultTypes());
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    Flattened[V] = NewOp->getResult(0);
    return NewOp->getResult(0);
  }

  Value buildFlatOffset(OpBuilder &Builder, Value Offset,
                        ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    auto Tensor = rankedTensor(Offset.getType());
    if (!Tensor || !llvm::equal(Tensor.getShape(), Shape))
      return {};
    std::optional<Value> Base = Linear.baseForAxes(Offset, Shape, Axes);
    if (!Base)
      return {};

    std::optional<int64_t> NumElements = numElements(Shape);
    if (!NumElements || *NumElements > std::numeric_limits<int32_t>::max())
      return {};

    Type ResultTy = flattenedType(Offset.getType());
    if (!ResultTy)
      return {};
    Location Loc = Offset.getLoc();
    Value BaseScalar;
    if (*Base) {
      BaseScalar = buildUniformScalar(Builder, Loc, *Base);
      if (!BaseScalar)
        return {};
    }

    Value Range = Builder.create<tile::MakeRangeOp>(
        Loc, ResultTy, Builder.getI32IntegerAttr(0),
        Builder.getI32IntegerAttr(static_cast<int32_t>(*NumElements)));
    if (!*Base)
      return Range;

    Value BaseSplat =
        Builder.create<tile::SplatOp>(Loc, ResultTy, BaseScalar).getResult();
    return Builder.create<arith::AddIOp>(Loc, Range, BaseSplat).getResult();
  }

  Value buildFlatMask(OpBuilder &Builder, tile::MaskOp Mask,
                      ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    std::optional<unsigned> BoundOperand =
        flatMaskBoundOperand(Mask, Shape, Axes);
    if (!BoundOperand)
      return {};

    Value Offset = MaskOffsets.lookup(Mask.getResult());
    Value FlatOffset = buildFlatOffset(Builder, Offset, Shape, Axes);
    Value Bound = Linear.splatScalar(Mask.getInputs()[*BoundOperand]);
    if (!FlatOffset || !Bound)
      return {};
    Type OffsetTy = FlatOffset.getType();
    Value BoundSplat =
        Builder.create<tile::SplatOp>(Mask.getLoc(), OffsetTy, Bound)
            .getResult();
    return Builder
        .create<arith::CmpIOp>(Mask.getLoc(), arith::CmpIPredicate::slt,
                               FlatOffset, BoundSplat)
        .getResult();
  }

  bool canBuildFlatOffset(Value Offset, ArrayRef<int64_t> Shape,
                          ArrayRef<unsigned> Axes) {
    auto Tensor = rankedTensor(Offset.getType());
    if (!Tensor || !llvm::equal(Tensor.getShape(), Shape))
      return false;
    if (!Linear.baseForAxes(Offset, Shape, Axes))
      return false;
    std::optional<int64_t> NumElements = numElements(Shape);
    return NumElements && *NumElements <= std::numeric_limits<int32_t>::max();
  }

  bool canFlattenOffset(Value Offset, ArrayRef<int64_t> Shape,
                        ArrayRef<unsigned> Axes) {
    return canBuildFlatOffset(Offset, Shape, Axes) ||
           canFlattenValue(Offset, Shape, Axes);
  }

  Value flattenOffset(OpBuilder &Builder, Value Offset,
                      ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    if (canBuildFlatOffset(Offset, Shape, Axes))
      return buildFlatOffset(Builder, Offset, Shape, Axes);
    return flattenValue(Builder, Offset, Shape, Axes);
  }

  bool canBuildFlatMask(tile::MaskOp Mask, ArrayRef<int64_t> Shape,
                        ArrayRef<unsigned> Axes) {
    return flatMaskBoundOperand(Mask, Shape, Axes).has_value();
  }

  bool canCloneFlatMask(tile::MaskOp Mask, ArrayRef<int64_t> Shape,
                        ArrayRef<unsigned> Axes) {
    for (Value Input : Mask.getInputs()) {
      if (rankedTensor(Input.getType()) &&
          !canFlattenValue(Input, Shape, Axes))
        return false;
    }
    return true;
  }

  Value cloneFlatMask(OpBuilder &Builder, tile::MaskOp Mask,
                      ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    SmallVector<Value, 4> Inputs;
    for (Value Input : Mask.getInputs()) {
      Value FlatInput = rankedTensor(Input.getType())
                            ? flattenValue(Builder, Input, Shape, Axes)
                            : materializeScalar(Builder, Input);
      if (!FlatInput)
        return {};
      Inputs.push_back(FlatInput);
    }
    Type ResultTy = flattenedType(Mask.getResult().getType());
    if (!ResultTy)
      return {};
    return Builder
        .create<tile::MaskOp>(Mask.getLoc(), ResultTy,
                              Mask.getPredicateAttr(), Inputs)
        .getResult();
  }

  std::optional<unsigned> flatMaskBoundOperand(tile::MaskOp Mask,
                                               ArrayRef<int64_t> Shape,
                                               ArrayRef<unsigned> Axes) {
    auto OffsetIt = MaskOffsets.find(Mask.getResult());
    if (OffsetIt == MaskOffsets.end())
      return std::nullopt;

    Value Offset = OffsetIt->second;
    std::optional<Value> Base = Linear.baseForAxes(Offset, Shape, Axes);
    if (!Base)
      return std::nullopt;

    IntegerSet Set = parseIntegerSet(Mask.getPredicate(), Mask->getContext());
    if (!Set || Set.getNumConstraints() != 1 || Set.isEq(0) ||
        Set.getNumInputs() != Mask.getInputs().size())
      return std::nullopt;

    SmallVector<int64_t, 8> InputCoeffs(Set.getNumInputs(), 0);
    int64_t Constant = 0;
    if (!collectAffineCoefficients(Set.getConstraint(0), Set.getNumDims(),
                                   InputCoeffs, Constant) ||
        Constant != -1)
      return std::nullopt;

    SmallVector<int64_t, 4> TileCoeffs(Shape.size(), 0);
    int BoundOperand = -1;
    int BaseOperand = -1;
    int64_t BaseScale = 0;
    for (auto It : llvm::enumerate(Mask.getInputs())) {
      int64_t Coeff = InputCoeffs[It.index()];
      if (Coeff == 0)
        continue;
      auto Form = Linear.form(It.value(), Shape.size());
      if (!Form)
        return std::nullopt;
      for (auto CoeffIt : llvm::enumerate(Form->Coeffs))
        TileCoeffs[CoeffIt.index()] += Coeff * CoeffIt.value();
      if (!isZero(Form->Coeffs))
        continue;

      Value Scalar = Linear.splatScalar(It.value());
      if (!Scalar)
        return std::nullopt;
      if (Coeff == 1 && BoundOperand == -1) {
        BoundOperand = static_cast<int>(It.index());
        continue;
      }
      if (*Base && BaseOperand == -1 &&
          scalarIsScaledValue(*Base, Scalar, -Coeff)) {
        BaseOperand = static_cast<int>(It.index());
        BaseScale = -Coeff;
        continue;
      }
      return std::nullopt;
    }

    SmallVector<int64_t, 4> Expected = Linear.flattenCoeffsForAxes(Shape, Axes);
    for (int64_t &Coeff : Expected)
      Coeff = -Coeff;
    if (!sameCoeffs(TileCoeffs, Expected) || BoundOperand < 0)
      return std::nullopt;
    if (*Base && (BaseOperand < 0 || BaseScale == 0))
      return std::nullopt;
    if (!*Base && BaseOperand >= 0)
      return std::nullopt;
    return static_cast<unsigned>(BoundOperand);
  }

  bool collectAffineCoefficients(AffineExpr Expr, unsigned NumDims,
                                 SmallVectorImpl<int64_t> &InputCoeffs,
                                 int64_t &Constant, int64_t Scale = 1) {
    if (auto ConstantExpr = Expr.dyn_cast<AffineConstantExpr>()) {
      Constant += Scale * ConstantExpr.getValue();
      return true;
    }
    if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
      InputCoeffs[Dim.getPosition()] += Scale;
      return true;
    }
    if (auto Sym = Expr.dyn_cast<AffineSymbolExpr>()) {
      InputCoeffs[NumDims + Sym.getPosition()] += Scale;
      return true;
    }
    if (auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>()) {
      if (Binary.getKind() == AffineExprKind::Add)
        return collectAffineCoefficients(Binary.getLHS(), NumDims, InputCoeffs,
                                         Constant, Scale) &&
               collectAffineCoefficients(Binary.getRHS(), NumDims, InputCoeffs,
                                         Constant, Scale);
      if (Binary.getKind() != AffineExprKind::Mul)
        return false;
      if (auto C = Binary.getLHS().dyn_cast<AffineConstantExpr>())
        return collectAffineCoefficients(Binary.getRHS(), NumDims, InputCoeffs,
                                         Constant, Scale * C.getValue());
      if (auto C = Binary.getRHS().dyn_cast<AffineConstantExpr>())
        return collectAffineCoefficients(Binary.getLHS(), NumDims, InputCoeffs,
                                         Constant, Scale * C.getValue());
      return false;
    }
    return false;
  }

  bool scalarIsScaledValue(Value Scaled, Value Scalar, int64_t Scale) {
    if (auto Splat = Scaled.getDefiningOp<tile::SplatOp>())
      Scaled = Splat.getSrc();

    if (Scale == 1 && !rankedTensor(Scaled.getType()))
      return Scaled == Scalar;

    auto Mul = Scaled.getDefiningOp<arith::MulIOp>();
    if (!Mul)
      return false;

    Value Lhs = uniformScalarSource(Mul.getLhs());
    Value Rhs = uniformScalarSource(Mul.getRhs());
    if (!Lhs || !Rhs)
      return false;

    if (Lhs == Scalar) {
      std::optional<int64_t> C = constantInteger(Rhs);
      return C && *C == Scale;
    }
    if (Rhs == Scalar) {
      std::optional<int64_t> C = constantInteger(Lhs);
      return C && *C == Scale;
    }
    return false;
  }

  Value uniformScalarSource(Value V) {
    if (!rankedTensor(V.getType()))
      return V;
    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return Splat.getSrc();
    return {};
  }

  Value buildUniformScalar(OpBuilder &Builder, Location Loc, Value V) {
    if (!rankedTensor(V.getType()))
      return V;

    if (auto Splat = V.getDefiningOp<tile::SplatOp>())
      return Splat.getSrc();

    Operation *Def = V.getDefiningOp();
    if (!Def || !isElementwiseCloneable(Def))
      return {};

    SmallVector<Value, 4> Operands;
    for (Value Operand : Def->getOperands()) {
      Value Scalar = buildUniformScalar(Builder, Loc, Operand);
      if (!Scalar)
        return {};
      Operands.push_back(Scalar);
    }

    SmallVector<Type, 2> ResultTypes;
    for (Type Ty : Def->getResultTypes()) {
      auto Tensor = rankedTensor(Ty);
      if (!Tensor)
        return {};
      ResultTypes.push_back(Tensor.getElementType());
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(Operands);
    State.addTypes(ResultTypes);
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    return NewOp->getResult(0);
  }

  Value cloneElementwise(OpBuilder &Builder, Operation *Def, Value ResultValue,
                         ArrayRef<int64_t> Shape, ArrayRef<unsigned> Axes) {
    SmallVector<Value, 4> Operands;
    for (Value Operand : Def->getOperands()) {
      if (rankedTensor(Operand.getType())) {
        Value Flat = flattenValue(Builder, Operand, Shape, Axes);
        if (!Flat)
          return {};
        Operands.push_back(Flat);
      } else {
        Operands.push_back(materializeScalar(Builder, Operand));
      }
    }

    SmallVector<Type, 2> ResultTypes;
    for (Type Ty : Def->getResultTypes()) {
      if (rankedTensor(Ty)) {
        if (!sameShape(Ty, Shape))
          return {};
        Type FlatTy = flattenedType(Ty);
        if (!FlatTy)
          return {};
        ResultTypes.push_back(FlatTy);
      } else {
        ResultTypes.push_back(Ty);
      }
    }

    OperationState State(Def->getLoc(), Def->getName());
    State.addOperands(Operands);
    State.addTypes(ResultTypes);
    State.addAttributes(Def->getAttrs());
    Operation *NewOp = Builder.create(State);
    for (auto It : llvm::zip_equal(Def->getResults(), NewOp->getResults()))
      Flattened[std::get<0>(It)] = std::get<1>(It);
    return Flattened.lookup(ResultValue);
  }

  bool canEraseDead(Operation *Op) {
    if (!Op || !Op->use_empty())
      return false;
    if (Op->getNumRegions() != 0)
      return false;
    if (auto Load = dyn_cast<tile::LoadOp>(Op))
      return !Load.getIsVolatile();
    return hasNoEffects(Op);
  }

  void eraseDeadCandidates() {
    SmallVector<Operation *, 32> Ops(DeadCandidates.begin(),
                                     DeadCandidates.end());
    llvm::sort(Ops, [](Operation *Lhs, Operation *Rhs) {
      if (Lhs == Rhs)
        return false;
      if (Lhs->isProperAncestor(Rhs))
        return false;
      if (Rhs->isProperAncestor(Lhs))
        return true;
      if (Lhs->getBlock() == Rhs->getBlock())
        return Rhs->isBeforeInBlock(Lhs);
      return Lhs < Rhs;
    });

    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (Operation *&Op : Ops) {
        if (Op->getBlock() && canEraseDead(Op)) {
          Op->erase();
          Op = nullptr;
          Changed = true;
        }
      }
      Ops.erase(std::remove(Ops.begin(), Ops.end(), nullptr), Ops.end());
    }
  }

  bool canEraseDeadRegion(Operation *Op) {
    if (!Op || !Op->use_empty())
      return false;
    if (auto For = dyn_cast<affine::AffineForOp>(Op))
      return loopBodyHasOnlyCloneableEffects(For);
    return false;
  }

  void eraseDeadRegionCandidates() {
    SmallVector<Operation *, 8> Ops(DeadRegionCandidates.begin(),
                                    DeadRegionCandidates.end());
    llvm::sort(Ops, [](Operation *Lhs, Operation *Rhs) {
      if (Lhs == Rhs)
        return false;
      if (Lhs->isProperAncestor(Rhs))
        return false;
      if (Rhs->isProperAncestor(Lhs))
        return true;
      if (Lhs->getBlock() == Rhs->getBlock())
        return Rhs->isBeforeInBlock(Lhs);
      return Lhs < Rhs;
    });

    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (Operation *&Op : Ops) {
        if (Op->getBlock() && canEraseDeadRegion(Op)) {
          Op->dropAllDefinedValueUses();
          Op->dropAllReferences();
          Op->erase();
          Op = nullptr;
          Changed = true;
        }
      }
      Ops.erase(std::remove(Ops.begin(), Ops.end(), nullptr), Ops.end());
    }
  }
};

class TileLiftAssignLayoutPass
    : public PassWrapper<TileLiftAssignLayoutPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftAssignLayoutPass)

  StringRef getArgument() const final { return "tilelift-assign-layout"; }

  StringRef getDescription() const final {
    return "Assign physical Tile IR layouts after semantic optimization";
  }

  void runOnOperation() final {
    getOperation().walk([&](func::FuncOp Func) { LayoutAssigner(Func).run(); });
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftAssignLayoutPass() {
  return std::make_unique<TileLiftAssignLayoutPass>();
}

} // namespace tile_lift
