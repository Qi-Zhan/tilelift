#include "TileLift/TileLangEmitAnalysis.h"
#include "TileLift/TileLangPrinter.h"
#include "TileLift/TileLangPrintUtils.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"

#include <cmath>
#include <functional>
#include <optional>
#include <string>

using namespace mlir;

namespace tile_lift {
namespace {

using tilelang::attrToString;
using tilelang::elementType;
using tilelang::indexList;
using tilelang::replaceAllInPlace;
using tilelang::replaceTokenInPlace;
using tilelang::sanitize;
using tilelang::shape;
using tilelang::shapeTuple;
using tilelang::tileLangType;
using tilelang::valueLiteral;

static std::optional<int64_t> constantIntValue(Value V) {
  auto Constant = V.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Int = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Int)
    return std::nullopt;
  return Int.getInt();
}

class TileLangPrinter {
public:
  TileLangPrinter(ModuleOp Module, raw_ostream &OS) : Module(Module), OS(OS) {}

  void print() {
    OS << "import tilelang\n";
    OS << "import tilelang.language as T\n\n";
    OS << "import torch\n\n";
    OS << "import tilelang.layout as TL\n\n";
    for (func::FuncOp Func : Module.getOps<func::FuncOp>()) {
      if (Func.isDeclaration() || Func->hasAttr("tile.extracted_block"))
        continue;
      std::string FuncName = sanitize(Func.getSymName());
      if (printHost(Func))
        printRunWrapper(FuncName);
      OS << "\n";
    }
  }

  bool failed() const { return Failed; }

private:
  ModuleOp Module;
  raw_ostream &OS;
  TileLangEmitAnalysis EmitAnalysis;
  DenseMap<Value, std::string> Names;
  DenseMap<Value, std::function<std::string(ArrayRef<std::string>)>>
      TensorExprs;
  struct PointerInfo {
    std::string Base;
    Value OffsetValue;
    std::function<std::string(ArrayRef<std::string>)> OffsetExpr;
  };
  DenseMap<Value, PointerInfo> Pointers;
  DenseMap<Value, std::string> FragmentLayouts;
  DenseMap<Value, Value> HostAliases;
  llvm::StringMap<std::string> FlatArgLengths;
  SmallVector<unsigned, 4> ZeroArgIndices;
  SmallVector<std::string, 3> BlockIds;
  int64_t CurrentThreads;
  unsigned NextValueName;
  bool Failed = false;

  void resetNames() {
    Names.clear();
    TensorExprs.clear();
    Pointers.clear();
    FragmentLayouts.clear();
    HostAliases.clear();
    FlatArgLengths.clear();
    ZeroArgIndices.clear();
    BlockIds.clear();
    CurrentThreads = 128;
    NextValueName = 0;
  }

  std::string name(Value V) {
    auto It = Names.find(V);
    if (It != Names.end())
      return It->second;
    std::string Result = valueLiteral(V);
    Names[V] = Result;
    return Result;
  }

  void bind(Value V, StringRef Name) { Names[V] = Name.str(); }

  std::string freshValue() { return "v" + std::to_string(NextValueName++); }

  std::string resultName(Value V) {
    auto It = Names.find(V);
    if (It != Names.end())
      return It->second;
    std::string Result = freshValue();
    bind(V, Result);
    return Result;
  }

  std::string tensorAnnotation(MemRefType Ty,
                               ArrayRef<std::string> DynamicDims) {
    SmallVector<std::string, 4> Dims;
    unsigned DynamicIndex = 0;
    for (int64_t Dim : Ty.getShape()) {
      if (Dim == ShapedType::kDynamic)
        Dims.push_back(DynamicDims[DynamicIndex++]);
      else
        Dims.push_back(std::to_string(Dim));
    }
    if (Dims.empty())
      return "T.Tensor((), " + tileLangType(Ty.getElementType()) + ")";
    return "T.Tensor((" + llvm::join(Dims, ", ") + ",), " +
           tileLangType(Ty.getElementType()) + ")";
  }

  std::string argAnnotation(Type Ty) {
    if (auto MemRef = dyn_cast<MemRefType>(Ty))
      return tensorAnnotation(MemRef, {});
    return tileLangType(Ty);
  }

  bool isZero(StringRef Expr) { return Expr == "0"; }

  bool isOne(StringRef Expr) { return Expr == "1"; }

  std::string addExpr(StringRef Lhs, StringRef Rhs) {
    if (isZero(Lhs))
      return Rhs.str();
    if (isZero(Rhs))
      return Lhs.str();
    return "(" + Lhs.str() + " + " + Rhs.str() + ")";
  }

  std::string subExpr(StringRef Lhs, StringRef Rhs) {
    if (isZero(Rhs))
      return Lhs.str();
    if (isZero(Lhs))
      return "(-" + Rhs.str() + ")";
    return "(" + Lhs.str() + " - " + Rhs.str() + ")";
  }

  std::string mulExpr(StringRef Lhs, StringRef Rhs) {
    if (isZero(Lhs) || isZero(Rhs))
      return "0";
    if (isOne(Lhs))
      return Rhs.str();
    if (isOne(Rhs))
      return Lhs.str();
    return "(" + Lhs.str() + " * " + Rhs.str() + ")";
  }

  struct LinearForm {
    std::string Base;
    SmallVector<std::string, 4> Coeffs;
  };

  LinearForm invariantForm(StringRef Base, unsigned Rank) {
    LinearForm Form;
    Form.Base = Base.str();
    Form.Coeffs.assign(Rank, "0");
    return Form;
  }

  bool hasLaneCoeff(const LinearForm &Form) {
    return llvm::any_of(
        Form.Coeffs, [&](const std::string &Coeff) { return !isZero(Coeff); });
  }

  std::optional<LinearForm> addForms(const LinearForm &Lhs,
                                     const LinearForm &Rhs) {
    if (Lhs.Coeffs.size() != Rhs.Coeffs.size())
      return std::nullopt;
    LinearForm Result;
    Result.Base = addExpr(Lhs.Base, Rhs.Base);
    for (auto It : llvm::zip(Lhs.Coeffs, Rhs.Coeffs))
      Result.Coeffs.push_back(addExpr(std::get<0>(It), std::get<1>(It)));
    return Result;
  }

  std::optional<LinearForm> subForms(const LinearForm &Lhs,
                                     const LinearForm &Rhs) {
    if (Lhs.Coeffs.size() != Rhs.Coeffs.size())
      return std::nullopt;
    LinearForm Result;
    Result.Base = subExpr(Lhs.Base, Rhs.Base);
    for (auto It : llvm::zip(Lhs.Coeffs, Rhs.Coeffs))
      Result.Coeffs.push_back(subExpr(std::get<0>(It), std::get<1>(It)));
    return Result;
  }

  std::optional<LinearForm> scaleForm(const LinearForm &Form, StringRef Scale) {
    LinearForm Result;
    Result.Base = mulExpr(Form.Base, Scale);
    for (const std::string &Coeff : Form.Coeffs)
      Result.Coeffs.push_back(mulExpr(Coeff, Scale));
    return Result;
  }

  std::string exprAt(Value V, ArrayRef<std::string> Indices) {
    auto Expr = TensorExprs.find(V);
    if (Expr != TensorExprs.end())
      return "(" + Expr->second(Indices) + ")";
    if (isa<ShapedType>(V.getType()))
      return name(V) + "[" +
             indexList(Indices.take_front(shape(V.getType()).size())) + "]";
    return name(V);
  }

  bool isElementwiseExpressionOp(Operation *Op) {
    return isa<arith::AddIOp, arith::AddFOp, arith::SubIOp, arith::SubFOp,
               arith::MulIOp, arith::MulFOp, arith::DivSIOp, arith::DivUIOp,
               arith::FloorDivSIOp, arith::DivFOp, arith::RemSIOp,
               arith::RemUIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
               arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
               arith::MaximumFOp, arith::MinimumFOp, arith::MaxSIOp,
               arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp, arith::NegFOp,
               arith::CmpIOp, arith::CmpFOp, arith::SelectOp,
               arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp,
               arith::TruncIOp, arith::ExtFOp, arith::TruncFOp,
               arith::SIToFPOp, arith::FPToSIOp, arith::FPToUIOp,
               arith::BitcastOp, math::AbsFOp, math::ExpOp, math::SinOp,
               math::CosOp, math::SqrtOp, math::LogOp, math::FloorOp,
               math::TanhOp, math::ErfOp, math::RsqrtOp, math::RoundEvenOp,
               math::PowFOp, tile::CastOp, tile::SelectOp, tile::SplatOp,
               tile::ExpandDimsOp, tile::BroadcastOp, tile::ReshapeOp,
               tile::TransOp>(Op);
  }

  bool flowsToCollective(Value V, unsigned Depth = 0) {
    if (Depth > 16)
      return false;
    for (Operation *User : V.getUsers()) {
      if (isa<tile::ReduceOp, tile::DotOp>(User))
        return true;
      if (User->getNumResults() == 1 && isElementwiseExpressionOp(User) &&
          flowsToCollective(User->getResult(0), Depth + 1))
        return true;
    }
    return false;
  }

  bool inlineableTensor(Value V) {
    auto Shaped = dyn_cast<ShapedType>(V.getType());
    if (!Shaped)
      return false;
    Type Elem = Shaped.getElementType();
    if (Elem.isIndex() || isa<IntegerType>(Elem))
      return true;
    if (isa<FloatType>(Elem))
      return V.hasOneUse() && !flowsToCollective(V);
    return false;
  }

  bool isPointerTensor(Type Ty) {
    auto Shaped = dyn_cast<ShapedType>(Ty);
    return Shaped && isa<tile::PointerType>(Shaped.getElementType());
  }

  std::string pointerOffsetExpr(Value Ptr, ArrayRef<std::string> Indices) {
    auto It = Pointers.find(Ptr);
    if (It == Pointers.end() || !It->second.OffsetExpr)
      return "0";
    return It->second.OffsetExpr(
        Indices.take_front(shape(Ptr.getType()).size()));
  }

  std::string pointerBaseExpr(Value Ptr) {
    auto It = Pointers.find(Ptr);
    return It == Pointers.end() ? name(Ptr) : It->second.Base;
  }

  void emitPointerTensor(
      Value Result, Value Source, StringRef Indent,
      std::function<std::string(ArrayRef<std::string>)> OffsetExpr) {
    resultName(Result);
    Pointers[Result] = PointerInfo{pointerBaseExpr(Source), Value(),
                                   std::move(OffsetExpr)};
  }

  std::string affineExpr(AffineExpr Expr, ArrayRef<std::string> Dims,
                         ArrayRef<std::string> Symbols) {
    if (auto Dim = Expr.dyn_cast<AffineDimExpr>())
      return Dims[Dim.getPosition()];
    if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>())
      return Symbols[Symbol.getPosition()];
    if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
      return std::to_string(Constant.getValue());
    if (auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>()) {
      std::string Lhs = affineExpr(Binary.getLHS(), Dims, Symbols);
      std::string Rhs = affineExpr(Binary.getRHS(), Dims, Symbols);
      switch (Binary.getKind()) {
      case AffineExprKind::Add:
        return "(" + Lhs + " + " + Rhs + ")";
      case AffineExprKind::Mul:
        return "(" + Lhs + " * " + Rhs + ")";
      case AffineExprKind::FloorDiv:
        return "(" + Lhs + " // " + Rhs + ")";
      case AffineExprKind::CeilDiv:
        return "T.ceildiv(" + Lhs + ", " + Rhs + ")";
      case AffineExprKind::Mod:
        return "(" + Lhs + " % " + Rhs + ")";
      default:
        return "<affine-expr>";
      }
    }
    return "<affine-expr>";
  }

  SmallVector<std::string, 4> affineMapResults(AffineMap Map,
                                               ValueRange Operands) {
    SmallVector<std::string, 4> Dims;
    SmallVector<std::string, 4> Symbols;
    for (unsigned I = 0; I < Map.getNumDims(); ++I)
      Dims.push_back(I < Operands.size() ? name(Operands[I])
                                          : ("dim" + std::to_string(I)));
    for (Value Operand : Operands.drop_front(Map.getNumDims()))
      Symbols.push_back(name(Operand));
    while (Symbols.size() < Map.getNumSymbols())
      Symbols.push_back("sym" + std::to_string(Symbols.size()));

    SmallVector<std::string, 4> Results;
    for (AffineExpr Result : Map.getResults())
      Results.push_back(affineExpr(Result, Dims, Symbols));
    return Results;
  }

  std::string affineMapLowerBound(AffineMap Map, ValueRange Operands) {
    SmallVector<std::string, 4> Results = affineMapResults(Map, Operands);
    if (Results.empty())
      return "0";
    return Results.size() == 1 ? Results.front()
                               : ("max(" + llvm::join(Results, ", ") + ")");
  }

  std::string affineMapUpperBound(AffineMap Map, ValueRange Operands) {
    SmallVector<std::string, 4> Results = affineMapResults(Map, Operands);
    if (Results.empty())
      return "0";
    return Results.size() == 1 ? Results.front()
                               : ("min(" + llvm::join(Results, ", ") + ")");
  }

  std::string constantLiteral(Attribute Value) {
    if (auto Int = dyn_cast<IntegerAttr>(Value)) {
      if (Int.getType().isInteger(1))
        return Int.getValue().isZero() ? "False" : "True";
      return std::to_string(Int.getInt());
    }
    if (auto Float = dyn_cast<FloatAttr>(Value)) {
      const APFloat &APF = Float.getValue();
      if (APF.isInfinity())
        return APF.isNegative() ? "-float(\"inf\")" : "float(\"inf\")";
      double AsDouble = Float.getValueAsDouble();
      if (std::isfinite(AsDouble)) {
        if (AsDouble < -3.0e38)
          return "-3.0e38";
        if (AsDouble > 3.0e38)
          return "3.0e38";
      }
      std::string Result;
      llvm::raw_string_ostream OS(Result);
      Float.getValue().print(OS);
      OS.flush();
      Result = StringRef(Result).trim().str();
      if (Result.find_first_of(".eE") == std::string::npos)
        Result += ".0";
      return Result;
    }
    return attrToString(Value);
  }

  std::string undefLiteral(Type Ty) {
    Ty = elementType(Ty);
    if (Ty.isInteger(1))
      return "False";
    if (Ty.isIndex() || Ty.isIntOrIndex())
      return "0";
    if (isa<FloatType>(Ty))
      return "0.0";
    return "0";
  }

  std::optional<LinearForm> linearForm(Value V, unsigned Rank) {
    if (!isa<ShapedType>(V.getType())) {
      if (auto Constant = V.getDefiningOp<arith::ConstantOp>())
        return invariantForm(constantLiteral(Constant.getValue()), Rank);
      return invariantForm(name(V), Rank);
    }

    if (auto MakeRange = V.getDefiningOp<tile::MakeRangeOp>()) {
      if (Rank != 1)
        return std::nullopt;
      LinearForm Form;
      Form.Base = std::to_string(MakeRange.getStart());
      Form.Coeffs.push_back("1");
      return Form;
    }

    if (auto Splat = V.getDefiningOp<tile::SplatOp>()) {
      if (auto Src = linearForm(Splat.getSrc(), Rank))
        return invariantForm(Src->Base, Rank);
      return std::nullopt;
    }

    if (auto ExpandDims = V.getDefiningOp<tile::ExpandDimsOp>()) {
      auto SrcRank = shape(ExpandDims.getSrc().getType()).size();
      auto Src = linearForm(ExpandDims.getSrc(), SrcRank);
      if (!Src || Rank != SrcRank + 1)
        return std::nullopt;
      LinearForm Result;
      Result.Base = Src->Base;
      unsigned SrcIndex = 0;
      for (unsigned I = 0; I < Rank; ++I) {
        if (I == ExpandDims.getAxis()) {
          Result.Coeffs.push_back("0");
          continue;
        }
        Result.Coeffs.push_back(Src->Coeffs[SrcIndex++]);
      }
      return Result;
    }

    if (auto Broadcast = V.getDefiningOp<tile::BroadcastOp>()) {
      SmallVector<int64_t, 4> SrcShape = shape(Broadcast.getSrc().getType());
      auto Src = linearForm(Broadcast.getSrc(), SrcShape.size());
      if (!Src || Rank < SrcShape.size())
        return std::nullopt;
      LinearForm Result;
      Result.Base = Src->Base;
      Result.Coeffs.assign(Rank, "0");
      unsigned Offset = Rank - SrcShape.size();
      for (unsigned I = 0; I < SrcShape.size(); ++I) {
        if (SrcShape[I] == 1)
          continue;
        for (unsigned J = 0; J < Src->Coeffs.size(); ++J)
          if (!isZero(Src->Coeffs[J]) && J != I)
            return std::nullopt;
        Result.Coeffs[I + Offset] = Src->Coeffs[I];
      }
      return Result;
    }

    if (auto Trans = V.getDefiningOp<tile::TransOp>()) {
      auto Src = linearForm(Trans.getSrc(), Rank);
      if (!Src)
        return std::nullopt;
      LinearForm Result;
      Result.Base = Src->Base;
      Result.Coeffs.assign(Rank, "0");
      for (auto It : llvm::enumerate(Trans.getOrder())) {
        unsigned SrcAxis = static_cast<unsigned>(It.value());
        if (SrcAxis >= Rank)
          return std::nullopt;
        Result.Coeffs[It.index()] = Src->Coeffs[SrcAxis];
      }
      return Result;
    }

    if (auto BinaryAdd = V.getDefiningOp<arith::AddIOp>()) {
      auto Lhs = linearForm(BinaryAdd.getLhs(), Rank);
      auto Rhs = linearForm(BinaryAdd.getRhs(), Rank);
      if (!Lhs || !Rhs)
        return std::nullopt;
      return addForms(*Lhs, *Rhs);
    }
    if (auto BinaryAdd = V.getDefiningOp<arith::AddFOp>()) {
      auto Lhs = linearForm(BinaryAdd.getLhs(), Rank);
      auto Rhs = linearForm(BinaryAdd.getRhs(), Rank);
      if (!Lhs || !Rhs)
        return std::nullopt;
      return addForms(*Lhs, *Rhs);
    }

    if (auto BinarySub = V.getDefiningOp<arith::SubIOp>()) {
      auto Lhs = linearForm(BinarySub.getLhs(), Rank);
      auto Rhs = linearForm(BinarySub.getRhs(), Rank);
      if (!Lhs || !Rhs)
        return std::nullopt;
      return subForms(*Lhs, *Rhs);
    }
    if (auto BinarySub = V.getDefiningOp<arith::SubFOp>()) {
      auto Lhs = linearForm(BinarySub.getLhs(), Rank);
      auto Rhs = linearForm(BinarySub.getRhs(), Rank);
      if (!Lhs || !Rhs)
        return std::nullopt;
      return subForms(*Lhs, *Rhs);
    }

    if (auto BinaryMul = V.getDefiningOp<arith::MulIOp>()) {
      auto Lhs = linearForm(BinaryMul.getLhs(), Rank);
      auto Rhs = linearForm(BinaryMul.getRhs(), Rank);
      if (!Lhs || !Rhs)
        return std::nullopt;
      if (!hasLaneCoeff(*Lhs))
        return scaleForm(*Rhs, Lhs->Base);
      if (!hasLaneCoeff(*Rhs))
        return scaleForm(*Lhs, Rhs->Base);
      return std::nullopt;
    }
    if (auto BinaryMul = V.getDefiningOp<arith::MulFOp>()) {
      auto Lhs = linearForm(BinaryMul.getLhs(), Rank);
      auto Rhs = linearForm(BinaryMul.getRhs(), Rank);
      if (!Lhs || !Rhs)
        return std::nullopt;
      if (!hasLaneCoeff(*Lhs))
        return scaleForm(*Rhs, Lhs->Base);
      if (!hasLaneCoeff(*Rhs))
        return scaleForm(*Lhs, Rhs->Base);
      return std::nullopt;
    }

    if (auto Cast = V.getDefiningOp<arith::IndexCastOp>())
      return linearForm(Cast.getIn(), Rank);
    if (auto Cast = V.getDefiningOp<arith::ExtSIOp>())
      return linearForm(Cast.getIn(), Rank);
    if (auto Cast = V.getDefiningOp<arith::TruncIOp>())
      return linearForm(Cast.getIn(), Rank);

    return std::nullopt;
  }

  bool linearAccess(Value Ptr, SmallVectorImpl<std::string> &Strides,
                    std::string &Base) {
    auto It = Pointers.find(Ptr);
    if (It == Pointers.end() || !It->second.OffsetValue)
      return false;
    unsigned Rank = shape(Ptr.getType()).size();
    auto Form = linearForm(It->second.OffsetValue, Rank);
    if (!Form || Form->Coeffs.size() != Rank)
      return false;
    Base = Form->Base;
    Strides.assign(Form->Coeffs.begin(), Form->Coeffs.end());
    return true;
  }

  std::string flatLengthForBase(StringRef Base) {
    auto It = FlatArgLengths.find(Base);
    return It == FlatArgLengths.end() ? std::string() : It->second;
  }

  std::string flatRegion(Value Ptr, Type ElementType,
                         ArrayRef<int64_t> TileShape, StringRef BaseOffset,
                         ArrayRef<std::string> Strides) {
    std::string Base = pointerBaseExpr(Ptr);
    TileLangCopyRegionPlan Plan = EmitAnalysis.analyzeFlatCopyRegion(
        Base, flatLengthForBase(Base), ElementType, TileShape, BaseOffset,
        Strides);
    return Plan.Supported ? Plan.Region : "";
  }

  void emitParallel(ArrayRef<int64_t> Shape, StringRef Indent,
                    function_ref<void(ArrayRef<std::string>, StringRef)> Body) {
    if (Shape.empty()) {
      Body({}, Indent);
      return;
    }

    SmallVector<std::string, 4> Indices;
    SmallVector<std::string, 4> Extents;
    for (unsigned I = 0; I < Shape.size(); ++I) {
      Indices.push_back("i" + std::to_string(I));
      Extents.push_back(
          Shape[I] == ShapedType::kDynamic ? "N" : std::to_string(Shape[I]));
    }

    OS << Indent << "for " << llvm::join(Indices, ", ") << " in T.Parallel("
       << llvm::join(Extents, ", ") << "):\n";
    Body(Indices, Indent.str() + "    ");
  }

  void emitSerial(ArrayRef<int64_t> Shape, StringRef Indent,
                  function_ref<void(ArrayRef<std::string>, StringRef)> Body) {
    SmallVector<std::string, 4> Indices;
    emitSerialRecursive(Shape, Indent, Body, Indices, 0);
  }

  void emitSerialRecursive(
      ArrayRef<int64_t> Shape, StringRef Indent,
      function_ref<void(ArrayRef<std::string>, StringRef)> Body,
      SmallVectorImpl<std::string> &Indices, unsigned Dim) {
    if (Dim == Shape.size()) {
      Body(Indices, Indent);
      return;
    }
    std::string Index = "i" + std::to_string(Dim);
    std::string Extent =
        Shape[Dim] == ShapedType::kDynamic ? "N" : std::to_string(Shape[Dim]);
    OS << Indent << "for " << Index << " in T.serial(0, " << Extent
       << "):\n";
    Indices.push_back(Index);
    emitSerialRecursive(Shape, Indent.str() + "    ", Body, Indices, Dim + 1);
    Indices.pop_back();
  }

  std::string linearIndex(ArrayRef<std::string> Indices,
                          ArrayRef<int64_t> Shape) {
    if (Indices.empty())
      return "0";
    std::string Result = Indices.front();
    for (unsigned I = 1; I < Indices.size(); ++I)
      Result = addExpr(mulExpr(Result, std::to_string(Shape[I])), Indices[I]);
    return Result;
  }

  void allocFragment(Value Result, StringRef Indent) {
    OS << Indent << resultName(Result) << " = T.alloc_fragment("
       << shapeTuple(Result.getType()) << ", " << tileLangType(Result.getType())
       << ")\n";
  }

  void tensorAssign(Value Result, StringRef Indent,
                    std::function<std::string(ArrayRef<std::string>)> Expr) {
    if (inlineableTensor(Result)) {
      TensorExprs[Result] = std::move(Expr);
      return;
    }
    allocFragment(Result, Indent);
    SmallVector<int64_t, 4> Shape = shape(Result.getType());
    emitParallel(Shape, Indent,
                 [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                   OS << BodyIndent << exprAt(Result, Indices) << " = "
                      << Expr(Indices) << "\n";
                 });
  }

  void materializeTensor(Value Result, StringRef Indent) {
    if (!isa<ShapedType>(Result.getType()))
      return;
    auto It = TensorExprs.find(Result);
    if (It == TensorExprs.end())
      return;

    allocFragment(Result, Indent);
    if (auto Load = Result.getDefiningOp<tile::LoadOp>()) {
      if (!Load.getMask()) {
        SmallVector<std::string, 4> Strides;
        std::string BaseOffset;
        if (linearAccess(Load.getPtr(), Strides, BaseOffset)) {
          std::string Region =
              flatRegion(Load.getPtr(), Result.getType(),
                         shape(Result.getType()), BaseOffset, Strides);
          if (!Region.empty()) {
            TensorExprs.erase(It);
            OS << Indent << "T.copy(" << Region << ", " << name(Result)
               << ")\n";
            return;
          }
        }
      }
    }

    std::function<std::string(ArrayRef<std::string>)> Expr =
        std::move(It->second);
    TensorExprs.erase(It);
    emitParallel(shape(Result.getType()), Indent,
                 [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                   OS << BodyIndent << exprAt(Result, Indices) << " = "
                      << Expr(Indices) << "\n";
                 });
  }

  void copyTensorToName(StringRef Target, Type TargetType, Value Source,
                        StringRef Indent) {
    emitParallel(shape(TargetType), Indent,
                 [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                   OS << BodyIndent << Target << "[" << indexList(Indices)
                      << "] = " << exprAt(Source, Indices) << "\n";
                 });
  }

  void copyTensorNameToName(StringRef Target, Type TargetType, StringRef Source,
                            StringRef Indent) {
    emitParallel(shape(TargetType), Indent,
                 [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                   std::string IndexText = indexList(Indices);
                   OS << BodyIndent << Target << "[" << IndexText
                      << "] = " << Source << "[" << IndexText << "]\n";
                 });
  }

  void allocFragmentNamed(StringRef Target, Type TargetType, StringRef Indent) {
    OS << Indent << Target << " = T.alloc_fragment(" << shapeTuple(TargetType)
       << ", " << tileLangType(TargetType) << ")\n";
  }

  std::string initLoopCarriedValue(Value Init, StringRef Indent) {
    std::string Iter = freshValue();
    if (isa<ShapedType>(Init.getType())) {
      allocFragmentNamed(Iter, Init.getType(), Indent);
      copyTensorToName(Iter, Init.getType(), Init, Indent);
      return Iter;
    }

    OS << Indent << Iter << " = " << name(Init) << "\n";
    return Iter;
  }

  std::string binaryPredicate(arith::CmpIPredicate Predicate) {
    return llvm::StringSwitch<std::string>(stringifyCmpIPredicate(Predicate))
        .Case("slt", "<")
        .Case("sle", "<=")
        .Case("sgt", ">")
        .Case("sge", ">=")
        .Case("ult", "<")
        .Case("ule", "<=")
        .Case("ugt", ">")
        .Case("uge", ">=")
        .Case("eq", "==")
        .Case("ne", "!=")
        .Default("<cmp>");
  }

  void printRunWrapper(StringRef FuncName) {
    std::string Compiled = "_compiled_" + FuncName.str();
    OS << "\n";
    OS << Compiled << " = None\n";
    OS << "def run(*args):\n";
    OS << "    global " << Compiled << "\n";
    OS << "    if " << Compiled << " is None:\n";
    OS << "        " << Compiled << " = tilelang.compile(" << FuncName
       << ", execution_backend=\"auto\", "
          "pass_configs={\"tl.disable_data_race_check\": True})\n";
    OS << "    args = tuple(arg.reshape(-1) if hasattr(arg, \"dim\") and "
          "arg.dim() > 1 else arg for arg in args)\n";
    OS << "    args = tuple(arg.view(torch.int64) if hasattr(arg, \"dtype\") "
          "and arg.dtype == torch.uint64 else arg for arg in args)\n";
    for (unsigned Index : ZeroArgIndices)
      OS << "    args[" << Index << "].zero_()\n";
    OS << "    return " << Compiled << "(*args)\n";
  }

  std::string binaryPredicate(arith::CmpFPredicate Predicate) {
    return llvm::StringSwitch<std::string>(stringifyCmpFPredicate(Predicate))
        .Case("olt", "<")
        .Case("ole", "<=")
        .Case("ogt", ">")
        .Case("oge", ">=")
        .Case("oeq", "==")
        .Case("one", "!=")
        .Default("<cmp>");
  }

  Value hostAliasRoot(Value V) {
    Value Current = V;
    while (true) {
      auto It = HostAliases.find(Current);
      if (It == HostAliases.end() || It->second == Current)
        return Current;
      Current = It->second;
    }
  }

  bool recordHostPrefix(Operation &Op, func::FuncOp Func) {
    StringRef Name = Op.getName().getStringRef();
    if (auto MakePtr = dyn_cast<tile::MakePtrOp>(Op)) {
      if (auto SourceArg =
              MakePtr->getAttrOfType<IntegerAttr>("tile.source_arg")) {
        unsigned ArgIndex = SourceArg.getInt();
        std::string Arg = ArgIndex < Func.getNumArguments()
                              ? name(Func.getArgument(ArgIndex))
                              : ("arg" + std::to_string(ArgIndex));
        bind(MakePtr.getResult(), Arg);
        Pointers[MakePtr.getResult()] = PointerInfo{Arg, Value(), nullptr};
        return true;
      }
    }
    if (Name == "polygeist.memref2pointer" && Op.getNumOperands() == 1 &&
        Op.getNumResults() == 1) {
      HostAliases[Op.getResult(0)] = hostAliasRoot(Op.getOperand(0));
      return true;
    }
    if (Name == "polygeist.pointer2memref" && Op.getNumOperands() == 1 &&
        Op.getNumResults() == 1) {
      HostAliases[Op.getResult(0)] = hostAliasRoot(Op.getOperand(0));
      return true;
    }
    if (Name == "llvm.mlir.zero" && Op.getNumResults() == 1) {
      HostAliases[Op.getResult(0)] = Op.getResult(0);
      return true;
    }
    if (auto Call = dyn_cast<func::CallOp>(Op)) {
      if (!Call.getCallee().startswith("cudaMemset"))
        return false;
      if (Call.getNumOperands() == 0)
        return true;
      Value Target = hostAliasRoot(Call.getOperand(0));
      if (auto BlockArg = dyn_cast<BlockArgument>(Target)) {
        unsigned ArgIndex = BlockArg.getArgNumber();
        if (!llvm::is_contained(ZeroArgIndices, ArgIndex))
          ZeroArgIndices.push_back(ArgIndex);
      }
      return true;
    }
    return false;
  }

  bool printHost(func::FuncOp Func) {
    resetNames();

    Operation *Launch = nullptr;
    func::CallOp LaunchCall;
    for (Operation &Op : Func.getBody().front().without_terminator()) {
      if (auto Parallel = dyn_cast<affine::AffineParallelOp>(Op)) {
        for (Operation &Nested : Parallel.getBody()->without_terminator()) {
          if (auto Call = dyn_cast<func::CallOp>(Nested)) {
            Launch = Parallel.getOperation();
            LaunchCall = Call;
            break;
          }
        }
      } else if (auto Parallel = dyn_cast<scf::ParallelOp>(Op)) {
        for (Operation &Nested : Parallel.getBody()->without_terminator()) {
          if (auto Call = dyn_cast<func::CallOp>(Nested)) {
            Launch = Parallel.getOperation();
            LaunchCall = Call;
            break;
          }
        }
      } else if (auto Call = dyn_cast<func::CallOp>(Op)) {
        if (isExtractedBlockCall(Call)) {
          Launch = Call.getOperation();
          LaunchCall = Call;
        }
      }
      if (LaunchCall)
        break;
    }

    if (!Launch || !LaunchCall) {
      OS << "# unsupported host function: " << Func.getSymName() << "\n";
      return false;
    }

    func::FuncOp BlockFunc =
        Module.lookupSymbol<func::FuncOp>(LaunchCall.getCallee());
    if (!BlockFunc) {
      OS << "# missing extracted block function: " << LaunchCall.getCallee()
         << "\n";
      return false;
    }

    printFuncHeader(Func);
    printPrefix(Func, Launch);
    printKernel(Func, Launch, LaunchCall, BlockFunc);
    return true;
  }

  bool isExtractedBlockCall(func::CallOp Call) {
    func::FuncOp Callee = Module.lookupSymbol<func::FuncOp>(Call.getCallee());
    return Callee && Callee->hasAttr("tile.extracted_block");
  }

  void printFuncHeader(func::FuncOp Func) {
    SmallVector<std::string, 8> Args;
    SmallVector<std::string, 8> DynamicDefs;
    for (auto It : llvm::enumerate(Func.getArguments())) {
      Type ArgType = It.value().getType();
      SmallVector<std::string, 4> DynamicDims;
      if (auto MemRef = dyn_cast<MemRefType>(ArgType)) {
        for (auto DimIt : llvm::enumerate(MemRef.getShape())) {
          if (DimIt.value() != ShapedType::kDynamic)
            continue;
          std::string DynamicName = "D" + std::to_string(It.index()) + "_" +
                                    std::to_string(DimIt.index());
          DynamicDefs.push_back(DynamicName + " = T.dynamic(\"" + DynamicName +
                                "\")");
          DynamicDims.push_back(DynamicName);
        }
      }
      std::string Arg = "arg" + std::to_string(It.index());
      if (auto MemRef = dyn_cast<MemRefType>(ArgType)) {
        Args.push_back(Arg + ": " + tensorAnnotation(MemRef, DynamicDims));
        if (MemRef.getRank() == 1) {
          if (MemRef.getDimSize(0) == ShapedType::kDynamic)
            FlatArgLengths[Arg] = DynamicDims.front();
          else
            FlatArgLengths[Arg] = std::to_string(MemRef.getDimSize(0));
        }
      } else {
        Args.push_back(Arg + ": " + argAnnotation(ArgType));
      }
      bind(It.value(), Arg);
    }
    for (StringRef Def : DynamicDefs)
      OS << Def << "\n";
    if (!DynamicDefs.empty())
      OS << "\n";
    OS << "@T.prim_func\n";
    OS << "def " << sanitize(Func.getSymName()) << "(";
    OS << llvm::join(Args, ", ") << "):\n";
  }

  void printPrefix(func::FuncOp Func, Operation *Launch) {
    for (Operation &Op : Func.getBody().front().without_terminator()) {
      if (&Op == Launch)
        break;
      if (recordHostPrefix(Op, Func))
        continue;
      if (printOperation(Op, "    "))
        continue;
      OS << "    # unsupported prefix: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
    }
  }

  std::string scfParallelTripCount(Value Lower, Value Upper, Value Step) {
    std::optional<int64_t> LowerValue = constantIntValue(Lower);
    std::optional<int64_t> StepValue = constantIntValue(Step);
    if (LowerValue && *LowerValue == 0 && StepValue && *StepValue == 1)
      return name(Upper);

    std::string LowerName = name(Lower);
    std::string UpperName = name(Upper);
    std::string StepName = name(Step);
    return "T.ceildiv(" + UpperName + " - " + LowerName + ", " + StepName + ")";
  }

  void printKernel(func::FuncOp HostFunc, Operation *Launch,
                   func::CallOp LaunchCall, func::FuncOp BlockFunc) {
    SmallVector<std::string, 3> Grid;
    if (auto AffineLaunch = dyn_cast<affine::AffineParallelOp>(Launch)) {
      AffineMap UpperMap = AffineLaunch.getUpperBoundsMap();
      for (AffineExpr Expr : UpperMap.getResults()) {
        SmallVector<std::string, 4> Dims;
        SmallVector<std::string, 4> Symbols;
        for (Value Operand : AffineLaunch.getUpperBoundsOperands())
          Symbols.push_back(name(Operand));
        Grid.push_back(affineExpr(Expr, Dims, Symbols));
      }
    } else if (auto ScfLaunch = dyn_cast<scf::ParallelOp>(Launch)) {
      for (auto It :
           llvm::seq<unsigned>(0, ScfLaunch.getInductionVars().size())) {
        Grid.push_back(scfParallelTripCount(ScfLaunch.getLowerBound()[It],
                                            ScfLaunch.getUpperBound()[It],
                                            ScfLaunch.getStep()[It]));
      }
    } else if (isa<func::CallOp>(Launch)) {
      Grid.push_back("1");
    }

    SmallVector<std::string, 3> Blocks;
    SmallVector<Value, 3> IVs;
    if (auto AffineLaunch = dyn_cast<affine::AffineParallelOp>(Launch))
      IVs.append(AffineLaunch.getIVs().begin(), AffineLaunch.getIVs().end());
    else if (auto ScfLaunch = dyn_cast<scf::ParallelOp>(Launch))
      IVs.append(ScfLaunch.getInductionVars().begin(),
                 ScfLaunch.getInductionVars().end());
    for (auto It : llvm::enumerate(IVs)) {
      std::string Block = "block_" + std::string(1, char('x' + It.index()));
      Blocks.push_back(Block);
      BlockIds.push_back(Block);
      bind(It.value(), Block);
    }
    if (Blocks.empty() && isa<func::CallOp>(Launch)) {
      Blocks.push_back("block_x");
      BlockIds.push_back("block_x");
    }

    CurrentThreads = blockTileSize(BlockFunc);
    OS << "    with T.Kernel(" << llvm::join(Grid, ", ")
       << ", threads=" << CurrentThreads << ") as ";
    if (Blocks.size() == 1)
      OS << Blocks.front() << ":\n";
    else
      OS << "(" << llvm::join(Blocks, ", ") << "):\n";

    bindBlockArguments(HostFunc, BlockFunc, LaunchCall);
    printBlockBody(BlockFunc, "        ");
  }

  void bindBlockArguments(func::FuncOp HostFunc, func::FuncOp BlockFunc,
                          func::CallOp Call) {
    for (auto It : llvm::enumerate(BlockFunc.getArguments())) {
      if (It.index() >= Call.getNumOperands())
        continue;
      Value Operand = Call.getOperand(It.index());
      if (isa<tile::PointerType>(It.value().getType()) &&
          Operand.getDefiningOp<tile::MakePtrOp>()) {
        std::string Arg = "arg" + std::to_string(It.index());
        if (It.index() < HostFunc.getNumArguments())
          Arg = name(HostFunc.getArgument(It.index()));
        bind(It.value(), Arg);
        Pointers[It.value()] = PointerInfo{Arg, Value(), nullptr};
        continue;
      }
      bind(It.value(), name(Operand));
    }
  }

  int64_t blockTileSize(func::FuncOp BlockFunc) {
    bool HasDot = BlockFunc.walk([](tile::DotOp) {
                       return WalkResult::interrupt();
                     }).wasInterrupted();
    if (!HasDot) {
      if (auto Threads =
              BlockFunc->getAttrOfType<IntegerAttr>("tile.block_threads")) {
        int64_t Value = Threads.getInt();
        if (Value > 0)
          return Value;
      }
    }

    if (auto Shape =
            BlockFunc->getAttrOfType<DenseI64ArrayAttr>("tile.block_shape")) {
      ArrayRef<int64_t> Dims = Shape.asArrayRef();
      if (Dims.size() == 1 && Dims.front() > 0)
        return Dims.front();
    }

    std::optional<int64_t> RangeSize;
    WalkResult RangeResult = BlockFunc.walk([&](tile::MakeRangeOp Range) {
      if (auto Tensor = dyn_cast<RankedTensorType>(Range.getResult().getType()))
        if (Tensor.getRank() == 1 && Tensor.getDimSize(0) > 0) {
          RangeSize = Tensor.getDimSize(0);
          return WalkResult::interrupt();
        }
      return WalkResult::advance();
    });
    if (RangeResult.wasInterrupted() && RangeSize)
      return *RangeSize;

    int64_t Size = 1;
    WalkResult Result = BlockFunc.walk([&](Operation *Op) {
      auto ShapeAttr = Op->getAttrOfType<ArrayAttr>("shape");
      if (!ShapeAttr || ShapeAttr.empty())
        return WalkResult::advance();
      for (Attribute Attr : ShapeAttr) {
        if (auto Int = dyn_cast<IntegerAttr>(Attr))
          Size *= Int.getInt();
      }
      return WalkResult::interrupt();
    });
    int64_t Fallback = Result.wasInterrupted() ? Size : 128;
    return Fallback;
  }

  bool printOperation(Operation &Op, StringRef Indent) {
    if (auto Constant = dyn_cast<arith::ConstantOp>(Op))
      return printConstant(Constant, Indent);
    if (auto Undef = dyn_cast<LLVM::UndefOp>(Op)) {
      resultName(Undef.getResult());
      OS << Indent << name(Undef.getResult()) << " = "
         << undefLiteral(Undef.getType()) << "\n";
      return true;
    }
    if (auto Cast = dyn_cast<arith::IndexCastOp>(Op))
      return printCast(Cast.getResult(), Cast.getIn(), Indent);
    if (auto Cast = dyn_cast<arith::ExtSIOp>(Op))
      return printIntegerCast(Cast.getOut(), Cast.getIn(), Indent,
                              IntegerCastKind::SignExtend);
    if (auto Cast = dyn_cast<arith::ExtUIOp>(Op))
      return printIntegerCast(Cast.getOut(), Cast.getIn(), Indent,
                              IntegerCastKind::ZeroExtend);
    if (auto Cast = dyn_cast<arith::TruncIOp>(Op))
      return printIntegerCast(Cast.getOut(), Cast.getIn(), Indent,
                              IntegerCastKind::Truncate);
    if (auto Cast = dyn_cast<arith::ExtFOp>(Op))
      return printCast(Cast.getResult(), Cast.getIn(), Indent);
    if (auto Cast = dyn_cast<arith::TruncFOp>(Op))
      return printCast(Cast.getResult(), Cast.getIn(), Indent);
    if (auto Cast = dyn_cast<arith::SIToFPOp>(Op))
      return printCast(Cast.getOut(), Cast.getIn(), Indent);
    if (auto Cast = dyn_cast<arith::FPToSIOp>(Op))
      return printCast(Cast.getOut(), Cast.getIn(), Indent);
    if (auto Cast = dyn_cast<arith::FPToUIOp>(Op))
      return printCast(Cast.getOut(), Cast.getIn(), Indent);
    if (auto Cast = dyn_cast<arith::BitcastOp>(Op))
      return printBitcast(Cast.getResult(), Cast.getIn(), Indent);
    if (auto Add = dyn_cast<arith::AddIOp>(Op))
      return printBinary(Add.getResult(), Add.getLhs(), "+", Add.getRhs(),
                         Indent);
    if (auto Add = dyn_cast<arith::AddFOp>(Op))
      return printBinary(Add.getResult(), Add.getLhs(), "+", Add.getRhs(),
                         Indent);
    if (auto Sub = dyn_cast<arith::SubIOp>(Op))
      return printBinary(Sub.getResult(), Sub.getLhs(), "-", Sub.getRhs(),
                         Indent);
    if (auto Sub = dyn_cast<arith::SubFOp>(Op))
      return printBinary(Sub.getResult(), Sub.getLhs(), "-", Sub.getRhs(),
                         Indent);
    if (auto Mul = dyn_cast<arith::MulIOp>(Op))
      return printBinary(Mul.getResult(), Mul.getLhs(), "*", Mul.getRhs(),
                         Indent);
    if (auto Mul = dyn_cast<arith::MulFOp>(Op))
      return printBinary(Mul.getResult(), Mul.getLhs(), "*", Mul.getRhs(),
                         Indent);
    if (auto Div = dyn_cast<arith::DivSIOp>(Op)) {
      TileLangBinaryCallPlan Plan = EmitAnalysis.analyzeSignedDiv(Div);
      if (!Plan.supported()) {
        Div.emitError(Plan.Diagnostic);
        Failed = true;
        return true;
      }
      return printCallBinary(Div.getResult(), Plan.Callee, Div.getLhs(),
                             Div.getRhs(), Indent);
    }
    if (auto Div = dyn_cast<arith::DivUIOp>(Op))
      return printBinary(Div.getResult(), Div.getLhs(), "//", Div.getRhs(),
                         Indent);
    if (auto Div = dyn_cast<arith::FloorDivSIOp>(Op))
      return printBinary(Div.getResult(), Div.getLhs(), "//", Div.getRhs(),
                         Indent);
    if (auto Div = dyn_cast<arith::DivFOp>(Op))
      return printFloatDiv(Div.getResult(), Div.getLhs(), Div.getRhs(),
                           Indent);
    if (auto Rem = dyn_cast<arith::RemSIOp>(Op)) {
      TileLangBinaryCallPlan Plan = EmitAnalysis.analyzeSignedRem(Rem);
      if (!Plan.supported()) {
        Rem.emitError(Plan.Diagnostic);
        Failed = true;
        return true;
      }
      return printCallBinary(Rem.getResult(), Plan.Callee, Rem.getLhs(),
                             Rem.getRhs(), Indent);
    }
    if (auto Rem = dyn_cast<arith::RemUIOp>(Op))
      return printBinary(Rem.getResult(), Rem.getLhs(), "%", Rem.getRhs(),
                         Indent);
    if (auto And = dyn_cast<arith::AndIOp>(Op))
      return printBinary(And.getResult(), And.getLhs(), "&", And.getRhs(),
                         Indent);
    if (auto Or = dyn_cast<arith::OrIOp>(Op))
      return printBinary(Or.getResult(), Or.getLhs(), "|", Or.getRhs(),
                         Indent);
    if (auto XOr = dyn_cast<arith::XOrIOp>(Op)) {
      TileLangBinaryExprPlan Plan = EmitAnalysis.analyzeXor(XOr);
      if (!Plan.supported()) {
        XOr.emitError(Plan.Diagnostic);
        Failed = true;
        return true;
      }
      return printBinary(XOr.getResult(), XOr.getLhs(), Plan.Operator,
                         XOr.getRhs(), Indent);
    }
    if (auto Shift = dyn_cast<arith::ShLIOp>(Op))
      return printBinary(Shift.getResult(), Shift.getLhs(), "<<",
                         Shift.getRhs(), Indent);
    if (auto Shift = dyn_cast<arith::ShRSIOp>(Op))
      return printBinary(Shift.getResult(), Shift.getLhs(), ">>",
                         Shift.getRhs(), Indent);
    if (auto Shift = dyn_cast<arith::ShRUIOp>(Op))
      return printBinary(Shift.getResult(), Shift.getLhs(), ">>",
                         Shift.getRhs(), Indent);
    if (auto Max = dyn_cast<arith::MaximumFOp>(Op))
      return printCallBinary(Max.getResult(), "T.max", Max.getLhs(),
                             Max.getRhs(), Indent);
    if (auto Max = dyn_cast<arith::MaxSIOp>(Op))
      return printCallBinary(Max.getResult(), "T.max", Max.getLhs(),
                             Max.getRhs(), Indent);
    if (auto Max = dyn_cast<arith::MaxUIOp>(Op))
      return printCallBinary(Max.getResult(), "T.max", Max.getLhs(),
                             Max.getRhs(), Indent);
    if (auto Min = dyn_cast<arith::MinimumFOp>(Op))
      return printCallBinary(Min.getResult(), "T.min", Min.getLhs(),
                             Min.getRhs(), Indent);
    if (auto Min = dyn_cast<arith::MinSIOp>(Op))
      return printCallBinary(Min.getResult(), "T.min", Min.getLhs(),
                             Min.getRhs(), Indent);
    if (auto Min = dyn_cast<arith::MinUIOp>(Op))
      return printCallBinary(Min.getResult(), "T.min", Min.getLhs(),
                             Min.getRhs(), Indent);
    if (auto Neg = dyn_cast<arith::NegFOp>(Op))
      return printNeg(Neg.getResult(), Neg.getOperand(), Indent);
    if (auto Cmp = dyn_cast<arith::CmpIOp>(Op))
      return printBinary(Cmp.getResult(), Cmp.getLhs(),
                         binaryPredicate(Cmp.getPredicate()), Cmp.getRhs(),
                         Indent);
    if (auto Cmp = dyn_cast<arith::CmpFOp>(Op))
      return printBinary(Cmp.getResult(), Cmp.getLhs(),
                         binaryPredicate(Cmp.getPredicate()), Cmp.getRhs(),
                         Indent);
    if (auto Select = dyn_cast<arith::SelectOp>(Op))
      return printSelect(Select.getResult(), Select.getCondition(),
                         Select.getTrueValue(), Select.getFalseValue(), Indent);
    if (auto Abs = dyn_cast<math::AbsFOp>(Op))
      return printCallUnary(Abs.getResult(), "T.abs", Abs.getOperand(), Indent);
    if (auto Exp = dyn_cast<math::ExpOp>(Op))
      return printCallUnary(Exp.getResult(),
                            Exp->hasAttr("tilelift.fast_math") ? "T.__exp"
                                                                : "T.exp",
                            Exp.getOperand(), Indent);
    if (auto Sin = dyn_cast<math::SinOp>(Op))
      return printCallUnary(Sin.getResult(), "T.sin", Sin.getOperand(), Indent);
    if (auto Cos = dyn_cast<math::CosOp>(Op))
      return printCallUnary(Cos.getResult(), "T.cos", Cos.getOperand(), Indent);
    if (auto Sqrt = dyn_cast<math::SqrtOp>(Op))
      return printCallUnary(Sqrt.getResult(), "T.sqrt", Sqrt.getOperand(),
                            Indent);
    if (auto Log = dyn_cast<math::LogOp>(Op))
      return printCallUnary(Log.getResult(), "T.log", Log.getOperand(), Indent);
    if (auto Floor = dyn_cast<math::FloorOp>(Op))
      return printCallUnary(Floor.getResult(), "T.floor", Floor.getOperand(),
                            Indent);
    if (auto Tanh = dyn_cast<math::TanhOp>(Op))
      return printCallUnary(Tanh.getResult(), "T.tanh", Tanh.getOperand(),
                            Indent);
    if (auto Erf = dyn_cast<math::ErfOp>(Op))
      return printCallUnary(Erf.getResult(), "T.erf", Erf.getOperand(), Indent);
    if (auto Rsqrt = dyn_cast<math::RsqrtOp>(Op))
      return printCallUnary(Rsqrt.getResult(), "T.rsqrt", Rsqrt.getOperand(),
                            Indent);
    if (auto RoundEven = dyn_cast<math::RoundEvenOp>(Op))
      return printCallUnary(RoundEven.getResult(), "T.nearbyint",
                            RoundEven.getOperand(), Indent);
    if (auto Pow = dyn_cast<math::PowFOp>(Op))
      return printPow(Pow.getResult(), Pow.getLhs(), Pow.getRhs(), Indent);
    if (auto Call = dyn_cast<func::CallOp>(Op))
      return printIntrinsicCall(Call, Indent);
    if (auto ProgramId = dyn_cast<tile::GetProgramIdOp>(Op))
      return printGetProgramId(ProgramId, Indent);
    if (auto NumPrograms = dyn_cast<tile::GetNumProgramsOp>(Op))
      return printGetNumPrograms(NumPrograms, Indent);
    if (auto MakePtr = dyn_cast<tile::MakePtrOp>(Op))
      return printMakePtr(MakePtr, Indent);
    if (auto MakeRange = dyn_cast<tile::MakeRangeOp>(Op))
      return printMakeRange(MakeRange, Indent);
    if (auto AddPtr = dyn_cast<tile::AddPtrOp>(Op))
      return printAddPtr(AddPtr, Indent);
    if (auto Extract = dyn_cast<tile::ExtractOp>(Op))
      return printExtract(Extract, Indent);
    if (auto Insert = dyn_cast<tile::InsertOp>(Op))
      return printInsert(Insert, Indent);
    if (auto Splat = dyn_cast<tile::SplatOp>(Op))
      return printSplat(Splat, Indent);
    if (auto ExpandDims = dyn_cast<tile::ExpandDimsOp>(Op))
      return printExpandDims(ExpandDims, Indent);
    if (auto Broadcast = dyn_cast<tile::BroadcastOp>(Op))
      return printBroadcast(Broadcast, Indent);
    if (auto Reshape = dyn_cast<tile::ReshapeOp>(Op))
      return printReshape(Reshape, Indent);
    if (auto Split = dyn_cast<tile::SplitOp>(Op))
      return printSplit(Split);
    if (auto Trans = dyn_cast<tile::TransOp>(Op))
      return printTrans(Trans, Indent);
    if (auto Load = dyn_cast<tile::LoadOp>(Op))
      return printLoad(Load, Indent);
    if (auto Store = dyn_cast<tile::StoreOp>(Op))
      return printStore(Store, Indent);
    if (auto Atomic = dyn_cast<tile::AtomicRMWOp>(Op))
      return printAtomic(Atomic, Indent);
    if (auto Cast = dyn_cast<tile::CastOp>(Op))
      return printCast(Cast.getResult(), Cast.getSrc(), Indent);
    if (auto Select = dyn_cast<tile::SelectOp>(Op))
      return printSelect(Select.getResult(), Select.getCond(),
                         Select.getTrueValue(), Select.getFalseValue(), Indent);
    if (auto Dot = dyn_cast<tile::DotOp>(Op))
      return printDot(Dot, Indent);
    if (auto Reduce = dyn_cast<tile::ReduceOp>(Op))
      return printReduce(Reduce, Indent);
    if (auto For = dyn_cast<affine::AffineForOp>(Op))
      return printAffineFor(For, Indent);
    if (auto For = dyn_cast<scf::ForOp>(Op))
      return printScfFor(For, Indent);
    if (auto While = dyn_cast<scf::WhileOp>(Op))
      return printScfWhile(While, Indent);
    if (Op.hasTrait<OpTrait::IsTerminator>())
      return true;
    return false;
  }

  bool printConstant(arith::ConstantOp Op, StringRef Indent) {
    resultName(Op.getResult());
    OS << Indent << name(Op.getResult()) << " = ";
    if (Op.getResult().getType().isInteger(1)) {
      auto Int = cast<IntegerAttr>(Op.getValue());
      OS << (Int.getValue().isZero() ? "False" : "True") << "\n";
      return true;
    }
    OS << constantLiteral(Op.getValue()) << "\n";
    return true;
  }

  bool printUnaryExpr(Value Result, StringRef Expr, StringRef Indent) {
    std::string ExprText = Expr.str();
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << Expr << "\n";
      return true;
    }
    tensorAssign(Result, Indent,
                 [=](ArrayRef<std::string>) { return ExprText; });
    return true;
  }

  bool printNeg(Value Result, Value Operand, StringRef Indent) {
    if (!isa<ShapedType>(Result.getType()))
      return printUnaryExpr(Result, "-" + name(Operand), Indent);
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return "-" + exprAt(Operand, Indices);
    });
    return true;
  }

  bool printPow(Value Result, Value Lhs, Value Rhs, StringRef Indent) {
    auto Expr = [=](ArrayRef<std::string> Indices) {
      return "T.exp(" + exprAt(Rhs, Indices) + " * T.log(" +
             exprAt(Lhs, Indices) + "))";
    };
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << Expr({}) << "\n";
      return true;
    }
    tensorAssign(Result, Indent, Expr);
    return true;
  }

  bool printCast(Value Result, Value Input, StringRef Indent) {
    auto CastExpr = [=](std::string InputExpr) {
      if (elementType(Result.getType()) == elementType(Input.getType()))
        return InputExpr;
      return "T.cast(" + InputExpr + ", " + tileLangType(Result.getType()) +
             ")";
    };
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << CastExpr(name(Input)) << "\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return CastExpr(exprAt(Input, Indices));
    });
    return true;
  }

  bool printBitcast(Value Result, Value Input, StringRef Indent) {
    auto BitcastExpr = [=](std::string InputExpr) {
      return "T.reinterpret(" + InputExpr + ", " + tileLangType(Result.getType()) +
             ")";
    };
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << BitcastExpr(name(Input))
         << "\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return BitcastExpr(exprAt(Input, Indices));
    });
    return true;
  }

  enum class IntegerCastKind { Truncate, SignExtend, ZeroExtend };

  unsigned integerWidth(Type Ty) {
    Ty = elementType(Ty);
    if (Ty.isIndex())
      return 64;
    if (auto Int = dyn_cast<IntegerType>(Ty))
      return Int.getWidth();
    return 0;
  }

  std::string maskToWidth(StringRef Expr, unsigned Width) {
    if (Width == 0 || Width >= 64)
      return Expr.str();
    if (Width == 32)
      return "T.reinterpret(T.cast(" + Expr.str() + ", T.uint32), T.int32)";
    uint64_t Mask = (uint64_t{1} << Width) - 1;
    return "((" + Expr.str() + ") & (" + std::to_string(Mask) + "))";
  }

  std::string tileLangIntegerType(unsigned Width, bool Signed) {
    if (!Signed)
      return "T.uint" + std::to_string(Width);
    return "T.int" + std::to_string(Width);
  }

  std::string integerCastExpr(StringRef Expr, Type InputTy, Type ResultTy,
                              IntegerCastKind Kind) {
    unsigned InputWidth = integerWidth(InputTy);
    unsigned ResultWidth = integerWidth(ResultTy);
    if (Kind == IntegerCastKind::Truncate)
      return maskToWidth(Expr, ResultWidth);
    if (InputWidth == 0 || ResultWidth == 0)
      return Expr.str();

    bool Signed = Kind == IntegerCastKind::SignExtend;
    std::string Bits = maskToWidth(Expr, InputWidth);
    std::string Narrow =
        "T.cast(" + Bits + ", " + tileLangIntegerType(InputWidth, false) + ")";
    std::string Interpreted = Signed
                                  ? "T.reinterpret(" + Narrow + ", " +
                                        tileLangIntegerType(InputWidth, true) +
                                        ")"
                                  : Narrow;
    if (InputWidth == ResultWidth && !Signed)
      return Interpreted;
    return "T.cast(" + Interpreted + ", " +
           tileLangIntegerType(ResultWidth, Signed) + ")";
  }

  bool printIntegerCast(Value Result, Value Input, StringRef Indent,
                        IntegerCastKind Kind) {
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = "
         << integerCastExpr(name(Input), Input.getType(), Result.getType(),
                            Kind)
         << "\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return integerCastExpr(exprAt(Input, Indices), Input.getType(),
                             Result.getType(), Kind);
    });
    return true;
  }

  bool printBinary(Value Result, Value Lhs, StringRef Op, Value Rhs,
                   StringRef Indent) {
    std::string OpText = Op.str();
    bool IsBoolResult = elementType(Result.getType()).isInteger(1);
    if (Op == "^" && IsBoolResult)
      OpText = "!=";
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << name(Lhs) << " " << OpText
         << " " << name(Rhs) << "\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return exprAt(Lhs, Indices) + " " + OpText + " " + exprAt(Rhs, Indices);
    });
    return true;
  }

  bool printFloatDiv(Value Result, Value Lhs, Value Rhs, StringRef Indent) {
    auto Expr = [=](ArrayRef<std::string> Indices) {
      return exprAt(Lhs, Indices) + " * T.ieee_frcp(" +
             exprAt(Rhs, Indices) + ")";
    };
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << name(Lhs)
         << " * T.ieee_frcp(" << name(Rhs) << ")\n";
      return true;
    }
    tensorAssign(Result, Indent, Expr);
    return true;
  }

  bool printCallUnary(Value Result, StringRef Callee, Value Operand,
                      StringRef Indent) {
    std::string CalleeText = Callee.str();
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << Callee << "(" << name(Operand)
         << ")\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return CalleeText + "(" + exprAt(Operand, Indices) + ")";
    });
    return true;
  }

  bool printCallBinary(Value Result, StringRef Callee, Value Lhs, Value Rhs,
                       StringRef Indent) {
    std::string CalleeText = Callee.str();
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = " << Callee << "(" << name(Lhs)
         << ", " << name(Rhs) << ")\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return CalleeText + "(" + exprAt(Lhs, Indices) + ", " +
             exprAt(Rhs, Indices) + ")";
    });
    return true;
  }

  bool printSelect(Value Result, Value Cond, Value TrueValue, Value FalseValue,
                   StringRef Indent) {
    if (!isa<ShapedType>(Result.getType())) {
      resultName(Result);
      OS << Indent << name(Result) << " = T.if_then_else(" << name(Cond) << ", "
         << name(TrueValue) << ", " << name(FalseValue) << ")\n";
      return true;
    }
    tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
      return "T.if_then_else(" + exprAt(Cond, Indices) + ", " +
             exprAt(TrueValue, Indices) + ", " + exprAt(FalseValue, Indices) +
             ")";
    });
    return true;
  }

  bool printIntrinsicCall(func::CallOp Call, StringRef Indent) {
    if (Call.getNumOperands() != 1 || Call.getNumResults() != 1)
      return false;
    StringRef Callee = Call.getCallee();
    StringRef Op;
    if (Callee == "__nv_sqrtf")
      Op = "T.sqrt";
    else if (Callee == "__nv_logf")
      Op = "T.log";
    else if (Callee == "__nv_expf")
      Op = "T.exp";
    else if (Callee == "__nv_tanhf")
      Op = "T.tanh";
    else
      return false;
    return printCallUnary(Call.getResult(0), Op, Call.getOperand(0), Indent);
  }

  bool printGetProgramId(tile::GetProgramIdOp Op, StringRef Indent) {
    unsigned Axis = static_cast<unsigned>(Op.getAxis());
    bind(Op.getResult(), freshValue());
    std::string Block = Axis < BlockIds.size()
                            ? BlockIds[Axis]
                            : ("T.get_block_idx(" + std::to_string(Axis) + ")");
    OS << Indent << name(Op.getResult()) << " = " << Block << "\n";
    return true;
  }

  bool printGetNumPrograms(tile::GetNumProgramsOp Op, StringRef Indent) {
    bind(Op.getResult(), freshValue());
    OS << Indent << name(Op.getResult()) << " = 0  # unsupported num_programs "
       << tile::stringifyProgramDim(Op.getAxis()) << "\n";
    return true;
  }

  bool printMakePtr(tile::MakePtrOp Op, StringRef Indent) {
    if (Op->hasAttr("tile.alloca")) {
      auto PtrTy = dyn_cast<tile::PointerType>(Op.getResult().getType());
      TileLangStoragePlan Plan = EmitAnalysis.analyzeStorage(Op);
      if (!PtrTy || !Plan.supported() || !Plan.FlatSize) {
        Op.emitError(Plan.Diagnostic.empty()
                         ? "cannot print local tt.make_ptr without static shape"
                         : Plan.Diagnostic);
        Failed = true;
        bind(Op.getResult(), valueLiteral(Op.getResult()));
        return true;
      }

      std::string Result = resultName(Op.getResult());
      OS << Indent << Result << " = T.alloc_shared((" << *Plan.FlatSize
         << ",), " << tileLangType(PtrTy.getPointeeType()) << ")\n";
      Pointers[Op.getResult()] = PointerInfo{Result, Value(), nullptr};
      return true;
    }
    Op.emitError("cannot print tt.make_ptr without tile.source_arg");
    Failed = true;
    bind(Op.getResult(), valueLiteral(Op.getResult()));
    return true;
  }

  bool printMakeRange(tile::MakeRangeOp Op, StringRef Indent) {
    int64_t Start = Op.getStart();
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      return std::to_string(Start) + " + " +
             (Indices.empty() ? "0" : Indices.front());
    });
    return true;
  }

  bool printAddPtr(tile::AddPtrOp Op, StringRef Indent) {
    resultName(Op.getResult());
    Value Ptr = Op.getPtr();
    Value Offset = Op.getOffset();
    std::string Base = pointerBaseExpr(Op.getPtr());
    Pointers[Op.getResult()] =
        PointerInfo{Base, Offset,
                    [this, Ptr, Offset](ArrayRef<std::string> Indices) {
                      return addExpr(pointerOffsetExpr(Ptr, Indices),
                                     exprAt(Offset, Indices));
                    }};
    OS << Indent << "# " << name(Op.getResult()) << " = ptr("
       << Base << ", " << name(Op.getOffset()) << ")\n";
    return true;
  }

  bool printExtract(tile::ExtractOp Op, StringRef Indent) {
    Value Src = Op.getSrc();
    SmallVector<Value, 4> FixedIndices(Op.getIndices());
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> SrcIndices(Indices.begin(), Indices.end());
      for (Value Index : FixedIndices)
        SrcIndices.push_back(name(Index));
      return exprAt(Src, SrcIndices);
    });
    return true;
  }

  bool printInsert(tile::InsertOp Op, StringRef Indent) {
    Value ValueToInsert = Op.getValue();
    Value Dest = Op.getDest();
    unsigned ValueRank = shape(ValueToInsert.getType()).size();
    SmallVector<Value, 4> FixedIndices(Op.getIndices());
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> ValueIndices(Indices.begin(),
                                               Indices.begin() + ValueRank);
      bool Match = true;
      for (auto It : llvm::enumerate(FixedIndices))
        Match &= Indices[ValueRank + It.index()] == name(It.value());
      if (Match)
        return exprAt(ValueToInsert, ValueIndices);
      return exprAt(Dest, Indices);
    });
    return true;
  }

  bool printSplat(tile::SplatOp Op, StringRef Indent) {
    Value Src = Op.getSrc();
    if (isPointerTensor(Op.getResult().getType())) {
      emitPointerTensor(
          Op.getResult(), Op.getSrc(), Indent,
          [=](ArrayRef<std::string>) { return pointerOffsetExpr(Src, {}); });
      return true;
    }
    if (auto Constant = Src.getDefiningOp<arith::ConstantOp>()) {
      resultName(Op.getResult());
      std::string Literal;
      if (elementType(Op.getResult().getType()).isInteger(1)) {
        auto Int = cast<IntegerAttr>(Constant.getValue());
        Literal = Int.getValue().isZero() ? "False" : "True";
      } else {
        Literal = constantLiteral(Constant.getValue());
      }
      TensorExprs[Op.getResult()] =
          [Literal](ArrayRef<std::string>) { return Literal; };
      return true;
    }
    tensorAssign(Op.getResult(), Indent,
                 [=](ArrayRef<std::string>) { return name(Src); });
    return true;
  }

  bool printExpandDims(tile::ExpandDimsOp Op, StringRef Indent) {
    unsigned Axis = Op.getAxis();
    Value Src = Op.getSrc();
    auto SrcIndices = [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> SrcIndices;
      for (unsigned I = 0; I < Indices.size(); ++I) {
        if (I != Axis)
          SrcIndices.push_back(Indices[I]);
      }
      return SrcIndices;
    };
    if (isPointerTensor(Op.getResult().getType())) {
      emitPointerTensor(Op.getResult(), Op.getSrc(), Indent,
                        [=](ArrayRef<std::string> Indices) {
                          return pointerOffsetExpr(Src, SrcIndices(Indices));
                        });
      return true;
    }
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      return exprAt(Src, SrcIndices(Indices));
    });
    return true;
  }

  bool printBroadcast(tile::BroadcastOp Op, StringRef Indent) {
    Value Src = Op.getSrc();
    SmallVector<int64_t, 4> SrcShape = shape(Src.getType());
    auto SrcIndices = [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> SrcIndices;
      unsigned Offset = Indices.size() - SrcShape.size();
      for (unsigned I = 0; I < SrcShape.size(); ++I)
        SrcIndices.push_back(SrcShape[I] == 1 ? "0" : Indices[I + Offset]);
      return SrcIndices;
    };
    if (isPointerTensor(Op.getResult().getType())) {
      emitPointerTensor(Op.getResult(), Op.getSrc(), Indent,
                        [=](ArrayRef<std::string> Indices) {
                          return pointerOffsetExpr(Src, SrcIndices(Indices));
                        });
      return true;
    }
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      return exprAt(Src, SrcIndices(Indices));
    });
    return true;
  }

  bool printReshape(tile::ReshapeOp Op, StringRef Indent) {
    Value Src = Op.getSrc();
    Value Result = Op.getResult();
    SmallVector<int64_t, 4> SrcShape = shape(Src.getType());
    SmallVector<int64_t, 4> DstShape = shape(Result.getType());
    auto SrcIndices = [=](ArrayRef<std::string> Indices) {
      std::string Linear = "0";
      for (unsigned I = 0; I < DstShape.size(); ++I) {
        std::string Term = Indices[I];
        for (unsigned J = I + 1; J < DstShape.size(); ++J)
          Term = "(" + Term + " * " + std::to_string(DstShape[J]) + ")";
        Linear = "(" + Linear + " + " + Term + ")";
      }
      SmallVector<std::string, 4> SrcIndices;
      for (unsigned I = 0; I < SrcShape.size(); ++I) {
        int64_t Stride = 1;
        for (unsigned J = I + 1; J < SrcShape.size(); ++J)
          Stride *= SrcShape[J];
        SrcIndices.push_back("((" + Linear + ") // " + std::to_string(Stride) +
                             ") % " + std::to_string(SrcShape[I]));
      }
      return SrcIndices;
    };
    if (isPointerTensor(Op.getResult().getType())) {
      emitPointerTensor(Op.getResult(), Op.getSrc(), Indent,
                        [=](ArrayRef<std::string> Indices) {
                          return pointerOffsetExpr(Src, SrcIndices(Indices));
                        });
      return true;
    }
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      return exprAt(Src, SrcIndices(Indices));
    });
    return true;
  }

  bool printSplit(tile::SplitOp Op) {
    Value Src = Op.getSrc();
    TensorExprs[Op.getOutLhs()] = [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> SrcIndices(Indices.begin(), Indices.end());
      SrcIndices.push_back("0");
      return exprAt(Src, SrcIndices);
    };
    TensorExprs[Op.getOutRhs()] = [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> SrcIndices(Indices.begin(), Indices.end());
      SrcIndices.push_back("1");
      return exprAt(Src, SrcIndices);
    };
    return true;
  }

  bool printTrans(tile::TransOp Op, StringRef Indent) {
    Value Src = Op.getSrc();
    SmallVector<int32_t, 4> Order(Op.getOrder().begin(), Op.getOrder().end());
    auto SrcIndices = [=](ArrayRef<std::string> Indices) {
      SmallVector<std::string, 4> SrcIndices(Order.size());
      for (auto It : llvm::enumerate(Order))
        SrcIndices[It.value()] = Indices[It.index()];
      return SrcIndices;
    };
    if (isPointerTensor(Op.getResult().getType())) {
      emitPointerTensor(Op.getResult(), Op.getSrc(), Indent,
                        [=](ArrayRef<std::string> Indices) {
                          return pointerOffsetExpr(Src, SrcIndices(Indices));
                        });
      return true;
    }
    tensorAssign(Op.getResult(), Indent, [=](ArrayRef<std::string> Indices) {
      return exprAt(Src, SrcIndices(Indices));
    });
    return true;
  }

  std::string pointerLoad(Value Ptr, ArrayRef<std::string> Indices) {
    return pointerBaseExpr(Ptr) + "[" + pointerOffsetExpr(Ptr, Indices) + "]";
  }

  bool offsetDependsOnLoad(Value Ptr) {
    auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>();
    if (!AddPtr)
      return false;
    llvm::SmallPtrSet<Value, 16> Visited;
    return valueDependsOnLoad(AddPtr.getOffset(), Visited);
  }

  bool valueDependsOnLoad(Value V, llvm::SmallPtrSetImpl<Value> &Visited) {
    if (!V || !Visited.insert(V).second)
      return false;
    Operation *Def = V.getDefiningOp();
    if (!Def)
      return false;
    if (isa<tile::LoadOp>(Def))
      return true;
    for (Value Operand : Def->getOperands())
      if (valueDependsOnLoad(Operand, Visited))
        return true;
    return false;
  }

  bool valueFeedsPointerOffset(Value V, llvm::SmallPtrSetImpl<Value> &Visited) {
    if (!V || !Visited.insert(V).second)
      return false;
    for (Operation *User : V.getUsers()) {
      if (auto AddPtr = dyn_cast<tile::AddPtrOp>(User)) {
        if (AddPtr.getOffset() == V)
          return true;
      }
      if (User->getNumResults() == 1 && isElementwiseExpressionOp(User) &&
          valueFeedsPointerOffset(User->getResult(0), Visited))
        return true;
    }
    return false;
  }

  bool printLoad(tile::LoadOp Op, StringRef Indent) {
    if (!isa<ShapedType>(Op.getResult().getType())) {
      resultName(Op.getResult());
      std::string Load = pointerLoad(Op.getPtr(), {});
      if (!Op.getMask()) {
        OS << Indent << name(Op.getResult()) << " = " << Load << "\n";
        return true;
      }
      std::string Other =
          Op.getOther() ? exprAt(Op.getOther(), {}) : std::string("0");
      OS << Indent << name(Op.getResult()) << " = T.if_then_else("
         << exprAt(Op.getMask(), {}) << ", " << Load << ", " << Other
         << ")\n";
      return true;
    }

    SmallVector<std::string, 4> LoadStrides;
    std::string LoadBaseOffset;
    SmallVector<int64_t, 4> Shape = shape(Op.getResult().getType());
    bool LinearLoad = linearAccess(Op.getPtr(), LoadStrides, LoadBaseOffset);
    bool OffsetDependsOnLoad = offsetDependsOnLoad(Op.getPtr());
    llvm::SmallPtrSet<Value, 16> PointerOffsetVisited;
    bool FeedsPointerOffset =
        valueFeedsPointerOffset(Op.getResult(), PointerOffsetVisited);
    std::optional<std::string> MaterializedOffset;
    if (OffsetDependsOnLoad) {
      MaterializedOffset = freshValue();
      auto AddPtr = Op.getPtr().getDefiningOp<tile::AddPtrOp>();
      Type OffsetType = AddPtr ? AddPtr.getOffset().getType()
                               : Op.getResult().getType();
      OS << Indent << *MaterializedOffset << " = T.alloc_fragment("
         << shapeTuple(Op.getResult().getType()) << ", "
         << tileLangType(elementType(OffsetType)) << ")\n";
      emitParallel(Shape, Indent,
                   [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                     OS << BodyIndent << *MaterializedOffset << "["
                        << indexList(Indices) << "] = "
                        << pointerOffsetExpr(Op.getPtr(), Indices) << "\n";
                   });
    }

    bool ReusedMaskedLoad = Op.getMask() && !Op.getResult().hasOneUse();
    if (!ReusedMaskedLoad && !OffsetDependsOnLoad && !FeedsPointerOffset &&
        inlineableTensor(Op.getResult())) {
      Value Result = Op.getResult();
      Value Ptr = Op.getPtr();
      Value Mask = Op.getMask();
      Value OtherValue = Op.getOther();
      tensorAssign(Result, Indent, [=](ArrayRef<std::string> Indices) {
        std::string Load = pointerLoad(Ptr, Indices);
        if (!Mask)
          return Load;
        std::string Other =
            OtherValue ? exprAt(OtherValue, Indices) : std::string("0");
        return "T.if_then_else(" + exprAt(Mask, Indices) + ", " + Load + ", " +
               Other + ")";
      });
      return true;
    }
    allocFragment(Op.getResult(), Indent);
    if (!Op.getMask()) {
      if (LinearLoad) {
        std::string Region =
            flatRegion(Op.getPtr(), Op.getResult().getType(),
                       shape(Op.getResult().getType()), LoadBaseOffset,
                       LoadStrides);
        if (!Region.empty()) {
          OS << Indent << "T.copy(" << Region << ", " << name(Op.getResult())
             << ")\n";
          return true;
        }
      }
    }
    auto EmitBody = [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
      std::string OffsetExpr = MaterializedOffset
                                   ? (*MaterializedOffset + "[" +
                                      indexList(Indices) + "]")
                                   : pointerOffsetExpr(Op.getPtr(), Indices);
      std::string LoadExpr =
          pointerBaseExpr(Op.getPtr()) + "[" + OffsetExpr + "]";
      if (!Op.getMask()) {
        OS << BodyIndent << exprAt(Op.getResult(), Indices) << " = "
           << LoadExpr << "\n";
        return;
      }
      OS << BodyIndent << "if " << exprAt(Op.getMask(), Indices) << ":\n";
      OS << BodyIndent << "    " << exprAt(Op.getResult(), Indices)
         << " = " << LoadExpr << "\n";
      OS << BodyIndent << "else:\n"
         << BodyIndent << "    " << exprAt(Op.getResult(), Indices) << " = "
         << (Op.getOther() ? exprAt(Op.getOther(), Indices) : std::string("0"))
         << "\n";
    };
    emitParallel(Shape, Indent, EmitBody);
    return true;
  }

  bool printStore(tile::StoreOp Op, StringRef Indent) {
    if (!Op.getMask()) {
      SmallVector<std::string, 4> Strides;
      std::string BaseOffset;
      if (linearAccess(Op.getPtr(), Strides, BaseOffset)) {
        std::string Region =
            flatRegion(Op.getPtr(), Op.getValue().getType(),
                       shape(Op.getValue().getType()), BaseOffset, Strides);
        bool SourceIsExpression =
            TensorExprs.find(Op.getValue()) != TensorExprs.end();
        bool SourceCanBeCopied =
            !SourceIsExpression || Op.getValue().getDefiningOp<tile::LoadOp>();
        if (!Region.empty() && SourceCanBeCopied) {
          materializeTensor(Op.getValue(), Indent);
          OS << Indent << "T.copy(" << name(Op.getValue()) << ", " << Region
             << ")\n";
          return true;
        }
      }
    }
    SmallVector<int64_t, 4> Shape = shape(Op.getValue().getType());
    emitParallel(Shape, Indent,
                 [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                   std::string StoreIndent = BodyIndent.str();
                   if (Op.getMask()) {
                     OS << BodyIndent << "if " << exprAt(Op.getMask(), Indices)
                        << ":\n";
                     StoreIndent += "    ";
                   }
                   OS << StoreIndent << pointerLoad(Op.getPtr(), Indices)
                      << " = " << exprAt(Op.getValue(), Indices) << "\n";
                 });
    return true;
  }

  bool printAtomic(tile::AtomicRMWOp Op, StringRef Indent) {
    SmallVector<int64_t, 4> Shape = shape(Op.getValue().getType());
    bool ResultUsed = !Op.getResult().use_empty();
    if (ResultUsed)
      allocFragment(Op.getResult(), Indent);
    emitParallel(Shape, Indent,
                 [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                   std::string AtomicIndent = BodyIndent.str();
                   if (Op.getMask()) {
                     OS << BodyIndent << "if " << exprAt(Op.getMask(), Indices)
                        << ":\n";
                     AtomicIndent += "    ";
                   }
                   OS << AtomicIndent;
                   if (ResultUsed)
                     OS << exprAt(Op.getResult(), Indices) << " = ";
                   OS << "T.atomic_add(" << pointerLoad(Op.getPtr(), Indices)
                      << ", " << exprAt(Op.getValue(), Indices)
                      << ", return_prev=" << (ResultUsed ? "True" : "False")
                      << ")\n";
                 });
    return true;
  }

  bool printDot(tile::DotOp Op, StringRef Indent) {
    TileLangDotPlan Plan = EmitAnalysis.analyzeDot(Op);
    if (!Plan.Supported) {
      Op.emitError(Plan.Diagnostic);
      Failed = true;
      return true;
    }
    ArrayRef<int64_t> Shape = Plan.ResultShape;

    materializeTensor(Op.getA(), Indent);
    materializeTensor(Op.getB(), Indent);
    materializeTensor(Op.getC(), Indent);
    allocFragment(Op.getResult(), Indent);
    if (Shape.size() == 2) {
      OS << Indent << "for i0, i1 in T.Parallel(" << Shape[0] << ", "
         << Shape[1] << "):\n";
      OS << Indent << "    " << name(Op.getResult())
         << "[i0, i1] = " << exprAt(Op.getC(), {"i0", "i1"}) << "\n";
    } else {
      copyTensorToName(name(Op.getResult()), Op.getResult().getType(),
                       Op.getC(), Indent);
    }

    if (Plan.BatchShape.empty()) {
      OS << Indent << "T.gemm(" << name(Op.getA()) << ", " << name(Op.getB())
         << ", " << name(Op.getResult()) << ", clear_accum=False)\n";
      return true;
    }

    auto MatrixView = [&](Value Buffer, int64_t Rows, int64_t Cols,
                          StringRef FlatOffset) {
      std::string ElemOffset;
      if (!isZero(FlatOffset))
        ElemOffset = ", elem_offset=" + FlatOffset.str();
      return "T.Buffer((" + std::to_string(Rows) + ", " +
             std::to_string(Cols) + "), " + tileLangType(Buffer.getType()) +
             ", " + name(Buffer) + ".data" + ElemOffset +
             ", scope=\"local.fragment\")";
    };

    emitSerial(Plan.BatchShape, Indent,
               [&](ArrayRef<std::string> BatchIndices, StringRef BodyIndent) {
                 std::string Batch = linearIndex(BatchIndices, Plan.BatchShape);
                 std::string AOffset =
                     mulExpr(mulExpr(Batch, std::to_string(Plan.M)),
                             std::to_string(Plan.K));
                 std::string BOffset =
                     mulExpr(mulExpr(Batch, std::to_string(Plan.K)),
                             std::to_string(Plan.N));
                 std::string COffset =
                     mulExpr(mulExpr(Batch, std::to_string(Plan.M)),
                             std::to_string(Plan.N));
                 OS << BodyIndent << "T.gemm("
                    << MatrixView(Op.getA(), Plan.M, Plan.K, AOffset) << ", "
                    << MatrixView(Op.getB(), Plan.K, Plan.N, BOffset) << ", "
                    << MatrixView(Op.getResult(), Plan.M, Plan.N, COffset)
                    << ", clear_accum=False)\n";
               });
    return true;
  }

  bool emitReduceLayout(Value Src, StringRef SrcName, Type SrcType, Value Dst,
                        StringRef DstName, ArrayRef<int64_t> DstShape,
                        unsigned Axis, StringRef Indent,
                        std::string *Diagnostic = nullptr) {
    TileLangReduceLayoutPlan Plan = EmitAnalysis.analyzeReduceLayout(
        Src, SrcName, SrcType, Dst, DstName, DstShape, Axis, CurrentThreads);
    if (!Plan.Supported) {
      if (Diagnostic)
        *Diagnostic = Plan.Diagnostic;
      return false;
    }

    SmallVector<std::string, 2> NewEntries;
    for (const TileLangReduceLayoutEntry &Layout : Plan.Entries) {
      Value Buffer = Layout.Buffer;
      StringRef Key = Layout.Key;
      StringRef Entry = Layout.Entry;
      auto Existing = FragmentLayouts.find(Buffer);
      if (Existing != FragmentLayouts.end())
        continue;
      FragmentLayouts[Buffer] = Key.str();
      NewEntries.push_back(Entry.str());
    }
    if (!NewEntries.empty())
      OS << Indent << "T.annotate_layout({" << llvm::join(NewEntries, ", ")
         << "})\n";
    return true;
  }

  bool printReduce(tile::ReduceOp Op, StringRef Indent) {
    if (Op.getNumOperands() != 1 || Op.getNumResults() != 1)
      return false;
    StringRef Kind = reduceKind(Op);
    if (Kind.empty())
      return false;

    Value Src = Op.getSrcs().front();
    Value Result = Op.getResults().front();
    SmallVector<int64_t, 4> SrcShape = shape(Src.getType());
    SmallVector<int64_t, 4> DstShape = shape(Result.getType());
    unsigned Axis = Op.getAxis();

    materializeTensor(Src, Indent);

    if (!isa<ShapedType>(Result.getType())) {
      std::string Var = resultName(Result);
      OS << Indent << Var << " = T.alloc_fragment((1,), "
         << tileLangType(Result.getType()) << ")\n";
      std::string Diagnostic;
      if (!emitReduceLayout(Src, name(Src), Src.getType(), Result, Var, {1},
                            Axis, Indent, &Diagnostic)) {
        Op.emitError(Diagnostic.empty()
                         ? "cannot prove TileLang reduce layout is legal"
                         : Diagnostic);
        Failed = true;
        return true;
      }
      if (Kind == "sum")
        OS << Indent << "T.reduce_sum(" << name(Src) << ", " << Var
           << ", dim=" << Axis << ", clear=True)\n";
      else if (Kind == "max")
        OS << Indent << "T.reduce_max(" << name(Src) << ", " << Var
           << ", dim=" << Axis << ", clear=True)\n";
      else
        OS << Indent << "T.reduce_min(" << name(Src) << ", " << Var
           << ", dim=" << Axis << ", clear=True)\n";
      bind(Result, Var + "[0]");
      return true;
    }

    allocFragment(Result, Indent);
    std::string Diagnostic;
    if (!emitReduceLayout(Src, name(Src), Src.getType(), Result, name(Result),
                          shape(Result.getType()), Axis, Indent,
                          &Diagnostic)) {
      Op.emitError(Diagnostic.empty()
                       ? "cannot prove TileLang reduce layout is legal"
                       : Diagnostic);
      Failed = true;
      return true;
    }
    if (Kind == "sum")
      OS << Indent << "T.reduce_sum(" << name(Src) << ", " << name(Result)
         << ", dim=" << Axis << ", clear=True)\n";
    else if (Kind == "max")
      OS << Indent << "T.reduce_max(" << name(Src) << ", " << name(Result)
         << ", dim=" << Axis << ", clear=True)\n";
    else
      OS << Indent << "T.reduce_min(" << name(Src) << ", " << name(Result)
         << ", dim=" << Axis << ", clear=True)\n";
    return true;
  }

  StringRef reduceKind(tile::ReduceOp Op) {
    if (Op.getCombiner().empty())
      return {};
    Block &Block = Op.getCombiner().front();
    auto Return = dyn_cast<tile::ReduceReturnOp>(Block.getTerminator());
    if (!Return || Return.getNumOperands() != 1)
      return {};
    Value Result = Return.getOperand(0);
    if (isa_and_nonnull<arith::AddFOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::AddIOp>(Result.getDefiningOp()))
      return "sum";
    if (isa_and_nonnull<arith::MaximumFOp>(Result.getDefiningOp()))
      return "max";
    if (isa_and_nonnull<arith::MaxSIOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::MaxUIOp>(Result.getDefiningOp()))
      return "max";
    if (isa_and_nonnull<arith::MinimumFOp>(Result.getDefiningOp()))
      return "min";
    if (isa_and_nonnull<arith::MinSIOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::MinUIOp>(Result.getDefiningOp()))
      return "min";
    if (StringRef CallKind = reduceCallKind(Result); !CallKind.empty())
      return CallKind;
    if (isIntegerMaxSelect(Result))
      return "max";
    if (isIntegerMinSelect(Result))
      return "min";
    return {};
  }

  StringRef reduceCallKind(Value Result) {
    auto Call = Result.getDefiningOp<func::CallOp>();
    if (!Call)
      return {};
    StringRef Callee = Call.getCallee();
    if (Callee.contains("fmax"))
      return "max";
    if (Callee.contains("fmin"))
      return "min";
    return {};
  }

  bool isIntegerMaxSelect(Value Result) {
    auto Select = Result.getDefiningOp<arith::SelectOp>();
    if (!Select)
      return false;
    auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp)
      return false;

    Value TrueValue = Select.getTrueValue();
    Value FalseValue = Select.getFalseValue();
    Value Lhs = Cmp.getLhs();
    Value Rhs = Cmp.getRhs();
    switch (Cmp.getPredicate()) {
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::ugt:
    case arith::CmpIPredicate::uge:
      return TrueValue == Lhs && FalseValue == Rhs;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ult:
    case arith::CmpIPredicate::ule:
      return TrueValue == Rhs && FalseValue == Lhs;
    default:
      return false;
    }
  }

  bool isIntegerMinSelect(Value Result) {
    auto Select = Result.getDefiningOp<arith::SelectOp>();
    if (!Select)
      return false;
    auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp)
      return false;

    Value TrueValue = Select.getTrueValue();
    Value FalseValue = Select.getFalseValue();
    Value Lhs = Cmp.getLhs();
    Value Rhs = Cmp.getRhs();
    switch (Cmp.getPredicate()) {
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::ugt:
    case arith::CmpIPredicate::uge:
      return TrueValue == Rhs && FalseValue == Lhs;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ult:
    case arith::CmpIPredicate::ule:
      return TrueValue == Lhs && FalseValue == Rhs;
    default:
      return false;
    }
  }

  bool printAffineFor(affine::AffineForOp For, StringRef Indent) {
    std::string IV = freshValue();
    bind(For.getInductionVar(), IV);
    std::string Lower =
        affineMapLowerBound(For.getLowerBoundMap(), For.getLowerBoundOperands());
    std::string Upper =
        affineMapUpperBound(For.getUpperBoundMap(), For.getUpperBoundOperands());
    SmallVector<std::string, 4> IterNames;
    for (auto It : llvm::enumerate(For.getRegionIterArgs())) {
      std::string Iter = initLoopCarriedValue(For.getInits()[It.index()],
                                              Indent);
      bind(It.value(), Iter);
      IterNames.push_back(Iter);
    }

    OS << Indent << "for " << IV << " in T.serial(" << Lower << ", " << Upper;
    if (For.getStep() != 1)
      OS << ", " << For.getStep();
    OS << "):\n";

    printBlockOps(*For.getBody(), Indent.str() + "    ");

    auto Yield =
        dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
    if (Yield) {
      for (auto It : llvm::enumerate(Yield.getOperands())) {
        if (It.index() >= IterNames.size())
          break;
        Value IterValue = For.getInits()[It.index()];
        if (isa<ShapedType>(IterValue.getType())) {
          emitParallel(
              shape(IterValue.getType()), Indent.str() + "    ",
              [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                OS << BodyIndent << IterNames[It.index()] << "["
                   << indexList(Indices)
                   << "] = " << exprAt(It.value(), Indices) << "\n";
              });
        } else {
          OS << Indent << "    " << IterNames[It.index()] << " = "
             << name(It.value()) << "\n";
        }
      }
    }

    for (auto It : llvm::enumerate(For.getResults())) {
      if (It.index() < IterNames.size())
        bind(It.value(), IterNames[It.index()]);
    }
    return true;
  }

  bool printScfFor(scf::ForOp For, StringRef Indent) {
    std::string IV = freshValue();
    bind(For.getInductionVar(), IV);
    SmallVector<std::string, 4> IterNames;
    for (auto It : llvm::enumerate(For.getRegionIterArgs())) {
      std::string Iter =
          initLoopCarriedValue(For.getInitArgs()[It.index()], Indent);
      bind(It.value(), Iter);
      IterNames.push_back(Iter);
    }

    OS << Indent << "for " << IV << " in T.serial("
       << name(For.getLowerBound()) << ", " << name(For.getUpperBound());
    if (name(For.getStep()) != "1")
      OS << ", " << name(For.getStep());
    OS << "):\n";

    printBlockOps(*For.getBody(), Indent.str() + "    ");

    auto Yield = dyn_cast<scf::YieldOp>(For.getBody()->getTerminator());
    if (Yield) {
      for (auto It : llvm::enumerate(Yield.getOperands())) {
        if (It.index() >= IterNames.size())
          break;
        Value IterValue = For.getInitArgs()[It.index()];
        if (isa<ShapedType>(IterValue.getType())) {
          emitParallel(
              shape(IterValue.getType()), Indent.str() + "    ",
              [&](ArrayRef<std::string> Indices, StringRef BodyIndent) {
                OS << BodyIndent << IterNames[It.index()] << "["
                   << indexList(Indices)
                   << "] = " << exprAt(It.value(), Indices) << "\n";
              });
        } else {
          OS << Indent << "    " << IterNames[It.index()] << " = "
             << name(It.value()) << "\n";
        }
      }
    }

    for (auto It : llvm::enumerate(For.getResults())) {
      if (It.index() < IterNames.size())
        bind(It.value(), IterNames[It.index()]);
    }
    return true;
  }

  bool printScfWhile(scf::WhileOp While, StringRef Indent) {
    if (While.getBefore().empty() || While.getAfter().empty())
      return false;
    Block &Before = While.getBefore().front();
    Block &After = While.getAfter().front();
    auto Condition = dyn_cast<scf::ConditionOp>(Before.getTerminator());
    auto Yield = dyn_cast<scf::YieldOp>(After.getTerminator());
    if (!Condition || !Yield)
      return false;

    if (While.getInits().empty() && While.getNumResults() == 0 &&
        Condition.getArgs().empty() && Yield.getOperands().empty())
      return printBoundedNoResultScfWhile(Before, After, Condition, Indent);

    SmallVector<std::string, 8> LoopVars;
    for (auto It : llvm::enumerate(While.getInits())) {
      std::string LoopVar = freshValue();
      LoopVars.push_back(LoopVar);
      bind(Before.getArgument(It.index()), LoopVar);
      if (isa<ShapedType>(It.value().getType())) {
        allocFragmentNamed(LoopVar, It.value().getType(), Indent);
        copyTensorToName(LoopVar, It.value().getType(), It.value(), Indent);
      } else {
        OS << Indent << LoopVar << " = " << name(It.value()) << "\n";
      }
    }
    printBlockOps(Before, Indent);
    OS << Indent << "while " << name(Condition.getCondition()) << ":\n";
    for (auto It : llvm::enumerate(After.getArguments())) {
      if (It.index() < Condition.getArgs().size()) {
        if (isa<ShapedType>(Condition.getArgs()[It.index()].getType()))
          materializeTensor(Condition.getArgs()[It.index()], Indent);
        bind(It.value(), name(Condition.getArgs()[It.index()]));
      }
    }
    printBlockOps(After, Indent.str() + "    ");
    SmallVector<std::pair<unsigned, std::string>, 8> TensorUpdates;
    SmallVector<std::string, 4> ScalarTargets;
    SmallVector<std::string, 4> ScalarSources;
    for (auto It : llvm::enumerate(Yield.getOperands())) {
      if (It.index() >= LoopVars.size())
        break;
      Type LoopType = While.getInits()[It.index()].getType();
      if (isa<ShapedType>(LoopType)) {
        std::string Temp = freshValue();
        allocFragmentNamed(Temp, LoopType, Indent.str() + "    ");
        copyTensorToName(Temp, LoopType, It.value(), Indent.str() + "    ");
        TensorUpdates.push_back({static_cast<unsigned>(It.index()), Temp});
        continue;
      }
      ScalarTargets.push_back(LoopVars[It.index()]);
      ScalarSources.push_back(name(It.value()));
    }
    if (!ScalarTargets.empty()) {
      OS << Indent << "    " << llvm::join(ScalarTargets, ", ") << " = "
         << llvm::join(ScalarSources, ", ") << "\n";
    }
    for (auto &Update : TensorUpdates)
      copyTensorNameToName(LoopVars[Update.first],
                           While.getInits()[Update.first].getType(),
                           Update.second, Indent.str() + "    ");
    for (auto It : llvm::enumerate(Before.getArguments()))
      bind(It.value(), LoopVars[It.index()]);
    printBlockOps(Before, Indent.str() + "    ");
    for (auto It : llvm::enumerate(While.getResults())) {
      if (It.index() < LoopVars.size())
        bind(It.value(), LoopVars[It.index()]);
    }
    return true;
  }

  int64_t boundedThreadScanTrips() const {
    int64_t Elements = CurrentThreads > 0 ? CurrentThreads * 2 : 1;
    int64_t Trips = 0;
    for (int64_t Stride = 1; Stride < Elements; Stride *= 2)
      ++Trips;
    return Trips;
  }

  bool printBoundedNoResultScfWhile(Block &Before, Block &After,
                                    scf::ConditionOp Condition,
                                    StringRef Indent) {
    printBlockOps(Before, Indent);
    std::string Active = freshValue();
    OS << Indent << Active << " = " << name(Condition.getCondition()) << "\n";
    OS << Indent << "for _ in T.serial(" << boundedThreadScanTrips() << "):\n";
    OS << Indent << "    if " << Active << ":\n";
    std::string BodyIndent = (Indent + "        ").str();
    printBlockOps(After, BodyIndent);
    printBlockOps(Before, BodyIndent);
    OS << BodyIndent << Active << " = " << name(Condition.getCondition())
       << "\n";
    return true;
  }

  void printBlockBody(func::FuncOp BlockFunc, StringRef Indent) {
    printBlockOps(BlockFunc.getBody().front(), Indent);
  }

  void printBlockOps(Block &Block, StringRef Indent) {
    for (Operation &Op : Block.without_terminator()) {
      if (printOperation(Op, Indent))
        continue;
      Failed = true;
      Op.emitError("cannot print unsupported operation to TileLang");
      return;
    }
  }
};

} // namespace

bool printTileLangModule(ModuleOp Module, raw_ostream &OS) {
  TileLangPrinter Printer(Module, OS);
  Printer.print();
  return !Printer.failed();
}

} // namespace tile_lift
