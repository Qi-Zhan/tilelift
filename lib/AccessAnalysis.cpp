#include "TileLift/AccessAnalysis.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/STLExtras.h"

#include <cassert>
#include <functional>

using namespace mlir;

namespace tile_lift {
namespace {

static SmallVector<int64_t, 4> rankedShape(Type Ty) {
  SmallVector<int64_t, 4> Shape;
  if (auto Tensor = dyn_cast<RankedTensorType>(Ty))
    llvm::append_range(Shape, Tensor.getShape());
  return Shape;
}

static bool sameShape(ArrayRef<int64_t> A, ArrayRef<int64_t> B) {
  return A.size() == B.size() && llvm::equal(A, B);
}

static FailureOr<SmallVector<int64_t, 4>> mergeShapes(ArrayRef<int64_t> A,
                                                      ArrayRef<int64_t> B) {
  if (A.empty())
    return SmallVector<int64_t, 4>(B);
  if (B.empty())
    return SmallVector<int64_t, 4>(A);
  if (!sameShape(A, B))
    return failure();
  return SmallVector<int64_t, 4>(A);
}

static void appendUniqueSymbols(SmallVectorImpl<Value> &Symbols,
                                ArrayRef<Value> NewSymbols) {
  for (Value Symbol : NewSymbols) {
    if (!llvm::is_contained(Symbols, Symbol))
      Symbols.push_back(Symbol);
  }
}

static AffineExpr remapSymbols(AffineExpr Expr, ArrayRef<Value> OldSymbols,
                               ArrayRef<Value> NewSymbols) {
  SmallVector<AffineExpr, 4> Replacements;
  Replacements.reserve(OldSymbols.size());
  MLIRContext *Context = Expr.getContext();
  for (Value Symbol : OldSymbols) {
    auto It = llvm::find(NewSymbols, Symbol);
    assert(It != NewSymbols.end() && "symbol must be present in merged list");
    Replacements.push_back(
        getAffineSymbolExpr(std::distance(NewSymbols.begin(), It), Context));
  }
  return Expr.replaceSymbols(Replacements);
}

static FailureOr<int64_t> constantExpr(AffineExpr Expr) {
  auto Constant = Expr.dyn_cast<AffineConstantExpr>();
  if (!Constant)
    return failure();
  return Constant.getValue();
}

static std::optional<int64_t> constantInteger(Value Value) {
  auto Constant = Value.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Attr)
    return std::nullopt;
  return Attr.getInt();
}

static bool collectLinear(AffineExpr Expr, MutableArrayRef<int64_t> Coeffs,
                          int64_t &Constant) {
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
    if (Dim.getPosition() >= Coeffs.size())
      return false;
    ++Coeffs[Dim.getPosition()];
    return true;
  }
  if (auto Cst = Expr.dyn_cast<AffineConstantExpr>()) {
    Constant += Cst.getValue();
    return true;
  }
  if (Expr.isa<AffineSymbolExpr>())
    return true;

  auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
  if (!Binary)
    return false;

  if (Binary.getKind() == AffineExprKind::Add)
    return collectLinear(Binary.getLHS(), Coeffs, Constant) &&
           collectLinear(Binary.getRHS(), Coeffs, Constant);

  if (Binary.getKind() != AffineExprKind::Mul)
    return false;

  FailureOr<int64_t> LhsConstant = constantExpr(Binary.getLHS());
  FailureOr<int64_t> RhsConstant = constantExpr(Binary.getRHS());
  AffineExpr NonConstant;
  int64_t Scale;
  if (succeeded(LhsConstant)) {
    Scale = *LhsConstant;
    NonConstant = Binary.getRHS();
  } else if (succeeded(RhsConstant)) {
    Scale = *RhsConstant;
    NonConstant = Binary.getLHS();
  } else {
    return false;
  }

  SmallVector<int64_t, 4> InnerCoeffs(Coeffs.size());
  int64_t InnerConstant = 0;
  if (!collectLinear(NonConstant, InnerCoeffs, InnerConstant))
    return false;
  for (auto It : llvm::enumerate(InnerCoeffs))
    Coeffs[It.index()] += Scale * It.value();
  Constant += Scale * InnerConstant;
  return true;
}

static bool collectLinearFull(AffineExpr Expr,
                              MutableArrayRef<int64_t> DimCoeffs,
                              MutableArrayRef<int64_t> SymbolCoeffs,
                              int64_t &Constant) {
  if (auto Dim = Expr.dyn_cast<AffineDimExpr>()) {
    if (Dim.getPosition() >= DimCoeffs.size())
      return false;
    ++DimCoeffs[Dim.getPosition()];
    return true;
  }
  if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>()) {
    if (Symbol.getPosition() >= SymbolCoeffs.size())
      return false;
    ++SymbolCoeffs[Symbol.getPosition()];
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
    return collectLinearFull(Binary.getLHS(), DimCoeffs, SymbolCoeffs,
                             Constant) &&
           collectLinearFull(Binary.getRHS(), DimCoeffs, SymbolCoeffs,
                             Constant);

  if (Binary.getKind() != AffineExprKind::Mul)
    return false;

  FailureOr<int64_t> LhsConstant = constantExpr(Binary.getLHS());
  FailureOr<int64_t> RhsConstant = constantExpr(Binary.getRHS());
  AffineExpr NonConstant;
  int64_t Scale;
  if (succeeded(LhsConstant)) {
    Scale = *LhsConstant;
    NonConstant = Binary.getRHS();
  } else if (succeeded(RhsConstant)) {
    Scale = *RhsConstant;
    NonConstant = Binary.getLHS();
  } else {
    return false;
  }

  SmallVector<int64_t, 4> InnerDimCoeffs(DimCoeffs.size());
  SmallVector<int64_t, 4> InnerSymbolCoeffs(SymbolCoeffs.size());
  int64_t InnerConstant = 0;
  if (!collectLinearFull(NonConstant, InnerDimCoeffs, InnerSymbolCoeffs,
                         InnerConstant))
    return false;
  for (auto It : llvm::enumerate(InnerDimCoeffs))
    DimCoeffs[It.index()] += Scale * It.value();
  for (auto It : llvm::enumerate(InnerSymbolCoeffs))
    SymbolCoeffs[It.index()] += Scale * It.value();
  Constant += Scale * InnerConstant;
  return true;
}

static AffineExpr buildLinearExpr(ArrayRef<int64_t> DimCoeffs,
                                  ArrayRef<int64_t> SymbolCoeffs,
                                  int64_t Constant, MLIRContext *Context) {
  AffineExpr Result = getAffineConstantExpr(Constant, Context);
  for (auto It : llvm::enumerate(DimCoeffs)) {
    if (It.value() == 0)
      continue;
    Result = Result + getAffineDimExpr(It.index(), Context) * It.value();
  }
  for (auto It : llvm::enumerate(SymbolCoeffs)) {
    if (It.value() == 0)
      continue;
    Result = Result + getAffineSymbolExpr(It.index(), Context) * It.value();
  }
  return Result;
}

static std::optional<AffineExpr>
simplifyDivOrModByShape(AffineExpr Expr, ArrayRef<int64_t> Shape,
                        unsigned NumSymbols, int64_t Divisor, bool IsMod) {
  if (Divisor <= 0)
    return std::nullopt;

  SmallVector<int64_t, 4> DimCoeffs(Shape.size());
  SmallVector<int64_t, 4> SymbolCoeffs(NumSymbols);
  int64_t Constant = 0;
  if (!collectLinearFull(Expr, DimCoeffs, SymbolCoeffs, Constant))
    return std::nullopt;

  SmallVector<int64_t, 4> QuotDimCoeffs(Shape.size());
  SmallVector<int64_t, 4> RemDimCoeffs(Shape.size());
  SmallVector<int64_t, 4> QuotSymbolCoeffs(NumSymbols);
  for (auto It : llvm::enumerate(DimCoeffs)) {
    int64_t Coeff = It.value();
    if (Coeff % Divisor == 0) {
      QuotDimCoeffs[It.index()] = Coeff / Divisor;
    } else {
      RemDimCoeffs[It.index()] = Coeff;
    }
  }
  for (auto It : llvm::enumerate(SymbolCoeffs)) {
    int64_t Coeff = It.value();
    if (Coeff % Divisor != 0)
      return std::nullopt;
    QuotSymbolCoeffs[It.index()] = Coeff / Divisor;
  }

  int64_t QuotConstant = Constant / Divisor;
  int64_t RemConstant = Constant % Divisor;
  if (RemConstant < 0)
    return std::nullopt;

  int64_t RemLower = RemConstant;
  int64_t RemUpper = RemConstant;
  for (auto It : llvm::enumerate(RemDimCoeffs)) {
    int64_t Coeff = It.value();
    int64_t Extent = Shape[It.index()];
    if (ShapedType::isDynamic(Extent) || Coeff < 0)
      return std::nullopt;
    RemUpper += Coeff * (Extent - 1);
  }
  if (RemLower < 0 || RemUpper >= Divisor)
    return std::nullopt;

  MLIRContext *Context = Expr.getContext();
  AffineExpr Result =
      IsMod ? buildLinearExpr(RemDimCoeffs, {}, RemConstant, Context)
            : buildLinearExpr(QuotDimCoeffs, QuotSymbolCoeffs, QuotConstant,
                              Context);
  return simplifyAffineExpr(Result, Shape.size(), NumSymbols);
}

static bool hasNonNegativeLowerBound(AffineExpr Expr, ArrayRef<int64_t> Shape) {
  SmallVector<int64_t, 4> Coeffs(Shape.size());
  int64_t Constant = 0;
  if (!collectLinear(Expr, Coeffs, Constant))
    return false;

  int64_t Lower = Constant;
  for (auto It : llvm::enumerate(Coeffs)) {
    int64_t Coeff = It.value();
    if (Coeff < 0)
      Lower += Coeff * (Shape[It.index()] - 1);
  }
  return Lower >= 0;
}

static FailureOr<TileExprImage> parseTileExpr(Value Input);
static FailureOr<PointerExprImage> parsePointerExpr(Value Ptr);

static FailureOr<TileExprImage> parseTileBinary(Value Input,
                                                AffineExprKind Kind) {
  Operation *Op = Input.getDefiningOp();
  if (!Op || Op->getNumOperands() != 2)
    return failure();

  FailureOr<TileExprImage> Lhs = parseTileExpr(Op->getOperand(0));
  FailureOr<TileExprImage> Rhs = parseTileExpr(Op->getOperand(1));
  if (failed(Lhs) || failed(Rhs))
    return failure();

  FailureOr<SmallVector<int64_t, 4>> Shape =
      mergeShapes(Lhs->Shape, Rhs->Shape);
  if (failed(Shape))
    return failure();

  SmallVector<Value, 4> Symbols;
  appendUniqueSymbols(Symbols, Lhs->Symbols);
  appendUniqueSymbols(Symbols, Rhs->Symbols);
  AffineExpr LhsExpr = remapSymbols(Lhs->Expr, Lhs->Symbols, Symbols);
  AffineExpr RhsExpr = remapSymbols(Rhs->Expr, Rhs->Symbols, Symbols);

  AffineExpr Expr;
  switch (Kind) {
  case AffineExprKind::Add:
    Expr = LhsExpr + RhsExpr;
    break;
  case AffineExprKind::Mul: {
    FailureOr<int64_t> LhsConstant = constantExpr(LhsExpr);
    FailureOr<int64_t> RhsConstant = constantExpr(RhsExpr);
    if (succeeded(LhsConstant))
      Expr = RhsExpr * *LhsConstant;
    else if (succeeded(RhsConstant))
      Expr = LhsExpr * *RhsConstant;
    else
      Expr = LhsExpr * RhsExpr;
    break;
  }
  case AffineExprKind::FloorDiv: {
    FailureOr<int64_t> Divisor = constantExpr(RhsExpr);
    if (failed(Divisor) || *Divisor <= 0)
      return failure();
    if (auto Simplified = simplifyDivOrModByShape(
            LhsExpr, Lhs->Shape, Symbols.size(), *Divisor, /*IsMod=*/false))
      Expr = *Simplified;
    else
      Expr = LhsExpr.floorDiv(*Divisor);
    break;
  }
  case AffineExprKind::Mod: {
    FailureOr<int64_t> Divisor = constantExpr(RhsExpr);
    if (failed(Divisor) || *Divisor <= 0)
      return failure();
    if (auto Simplified = simplifyDivOrModByShape(
            LhsExpr, Lhs->Shape, Symbols.size(), *Divisor, /*IsMod=*/true))
      Expr = *Simplified;
    else
      Expr = LhsExpr % *Divisor;
    break;
  }
  default:
    return failure();
  }

  Expr = simplifyAffineExpr(Expr, Shape->size(), Symbols.size());
  return TileExprImage{Expr, std::move(*Shape), std::move(Symbols)};
}

static FailureOr<TileExprImage> parseTileSub(Value Input) {
  Operation *Op = Input.getDefiningOp();
  if (!Op || Op->getNumOperands() != 2)
    return failure();

  FailureOr<TileExprImage> Lhs = parseTileExpr(Op->getOperand(0));
  FailureOr<TileExprImage> Rhs = parseTileExpr(Op->getOperand(1));
  if (failed(Lhs) || failed(Rhs))
    return failure();

  FailureOr<SmallVector<int64_t, 4>> Shape =
      mergeShapes(Lhs->Shape, Rhs->Shape);
  if (failed(Shape))
    return failure();

  SmallVector<Value, 4> Symbols;
  appendUniqueSymbols(Symbols, Lhs->Symbols);
  appendUniqueSymbols(Symbols, Rhs->Symbols);
  AffineExpr Expr = remapSymbols(Lhs->Expr, Lhs->Symbols, Symbols) -
                    remapSymbols(Rhs->Expr, Rhs->Symbols, Symbols);
  Expr = simplifyAffineExpr(Expr, Shape->size(), Symbols.size());
  return TileExprImage{Expr, std::move(*Shape), std::move(Symbols)};
}

static FailureOr<TileExprImage> parseTileExpr(Value Input) {
  MLIRContext *Context = Input.getContext();

  if (auto Range = Input.getDefiningOp<tile::MakeRangeOp>()) {
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    if (Shape.size() != 1)
      return failure();
    AffineExpr Expr = getAffineDimExpr(0, Context) + Range.getStart();
    return TileExprImage{Expr, std::move(Shape), {}};
  }

  if (auto Expand = Input.getDefiningOp<tile::ExpandDimsOp>()) {
    FailureOr<TileExprImage> Src = parseTileExpr(Expand.getSrc());
    if (failed(Src))
      return failure();
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    SmallVector<AffineExpr, 4> Replacements;
    for (unsigned I = 0; I < Src->Shape.size(); ++I) {
      unsigned NewDim = I < static_cast<unsigned>(Expand.getAxis()) ? I : I + 1;
      Replacements.push_back(getAffineDimExpr(NewDim, Context));
    }
    AffineExpr Expr = Src->Expr.replaceDims(Replacements);
    Expr = simplifyAffineExpr(Expr, Shape.size(), Src->Symbols.size());
    return TileExprImage{Expr, std::move(Shape), std::move(Src->Symbols)};
  }

  if (auto Broadcast = Input.getDefiningOp<tile::BroadcastOp>()) {
    FailureOr<TileExprImage> Src = parseTileExpr(Broadcast.getSrc());
    if (failed(Src))
      return failure();
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    if (Shape.size() != Src->Shape.size())
      return failure();
    return TileExprImage{Src->Expr, std::move(Shape),
                         std::move(Src->Symbols)};
  }

  if (auto Splat = Input.getDefiningOp<tile::SplatOp>()) {
    SmallVector<int64_t, 4> Shape = rankedShape(Input.getType());
    if (FailureOr<TileExprImage> Src = parseTileExpr(Splat.getSrc());
        succeeded(Src) && Src->Shape.empty())
      return TileExprImage{Src->Expr, std::move(Shape),
                           std::move(Src->Symbols)};
    if (std::optional<int64_t> Constant = constantInteger(Splat.getSrc()))
      return TileExprImage{getAffineConstantExpr(*Constant, Context),
                           std::move(Shape), {}};
    return TileExprImage{getAffineSymbolExpr(0, Context), std::move(Shape),
                         {Splat.getSrc()}};
  }

  if (auto Constant = Input.getDefiningOp<arith::ConstantOp>()) {
    auto Attr = dyn_cast<IntegerAttr>(Constant.getValue());
    if (!Attr)
      return failure();
    return TileExprImage{getAffineConstantExpr(Attr.getInt(), Context), {}, {}};
  }

  if (auto Cast = Input.getDefiningOp<arith::IndexCastOp>())
    return parseTileExpr(Cast.getIn());

  Operation *Def = Input.getDefiningOp();
  if (isa_and_nonnull<arith::AddIOp>(Def))
    return parseTileBinary(Input, AffineExprKind::Add);
  if (isa_and_nonnull<arith::SubIOp>(Def))
    return parseTileSub(Input);
  if (isa_and_nonnull<arith::MulIOp>(Def))
    return parseTileBinary(Input, AffineExprKind::Mul);
  if (isa_and_nonnull<arith::DivSIOp, arith::DivUIOp, arith::FloorDivSIOp>(Def))
    return parseTileBinary(Input, AffineExprKind::FloorDiv);
  if (isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(Def))
    return parseTileBinary(Input, AffineExprKind::Mod);

  if (auto Select = Input.getDefiningOp<arith::SelectOp>()) {
    auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (Cmp && Cmp.getPredicate() == arith::CmpIPredicate::slt) {
      FailureOr<TileExprImage> Lhs = parseTileExpr(Cmp.getLhs());
      FailureOr<TileExprImage> Rhs = parseTileExpr(Cmp.getRhs());
      if (succeeded(Lhs) && succeeded(Rhs)) {
        FailureOr<int64_t> RhsConstant = constantExpr(Rhs->Expr);
        if (succeeded(RhsConstant) && *RhsConstant == 0 &&
            hasNonNegativeLowerBound(Lhs->Expr, Lhs->Shape))
          return parseTileExpr(Select.getFalseValue());
      }
    }

    auto Add = Select.getTrueValue().getDefiningOp<arith::AddIOp>();
    if (!Add || Select.getFalseValue() != Add.getLhs())
      return failure();
    FailureOr<TileExprImage> AddRhs = parseTileExpr(Add.getRhs());
    if (failed(AddRhs) || failed(constantExpr(AddRhs->Expr)))
      return failure();

    Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp || Cmp.getPredicate() != arith::CmpIPredicate::slt ||
        Cmp.getLhs() != Select.getFalseValue())
      return failure();
    FailureOr<TileExprImage> CmpRhs = parseTileExpr(Cmp.getRhs());
    if (failed(CmpRhs))
      return failure();
    FailureOr<int64_t> CmpConstant = constantExpr(CmpRhs->Expr);
    if (failed(CmpConstant) || *CmpConstant != 0)
      return failure();
    return parseTileExpr(Select.getFalseValue());
  }

  if (!isa<RankedTensorType>(Input.getType()))
    return TileExprImage{getAffineSymbolExpr(0, Context), {}, {Input}};

  return failure();
}

static Value tileAccessPtr(Operation &Op) {
  if (auto Load = dyn_cast<tile::LoadOp>(Op))
    return Load.getPtr();
  if (auto Store = dyn_cast<tile::StoreOp>(Op))
    return Store.getPtr();
  return {};
}

static FailureOr<PointerExprImage> mergePointerOffset(PointerExprImage Base,
                                                      TileExprImage Offset) {
  FailureOr<SmallVector<int64_t, 4>> Shape =
      mergeShapes(Base.Shape, Offset.Shape);
  if (failed(Shape))
    return failure();

  SmallVector<Value, 4> Symbols;
  appendUniqueSymbols(Symbols, Base.Symbols);
  appendUniqueSymbols(Symbols, Offset.Symbols);
  AffineExpr BaseExpr = remapSymbols(Base.Expr, Base.Symbols, Symbols);
  AffineExpr OffsetExpr = remapSymbols(Offset.Expr, Offset.Symbols, Symbols);
  AffineExpr Expr = simplifyAffineExpr(BaseExpr + OffsetExpr, Shape->size(),
                                       Symbols.size());
  return PointerExprImage{Base.Base, Expr, std::move(*Shape),
                          std::move(Symbols)};
}

static FailureOr<PointerExprImage> parsePointerExpr(Value Ptr) {
  MLIRContext *Context = Ptr.getContext();
  if (auto Base = Ptr.getDefiningOp<tile::MakePtrOp>())
    return PointerExprImage{Base.getResult(), getAffineConstantExpr(0, Context),
                            {}, {}};

  if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
    return parsePointerExpr(Splat.getSrc());

  if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>()) {
    FailureOr<PointerExprImage> Base = parsePointerExpr(AddPtr.getPtr());
    FailureOr<TileExprImage> Offset = parseTileExpr(AddPtr.getOffset());
    if (failed(Base) || failed(Offset))
      return failure();
    return mergePointerOffset(std::move(*Base), std::move(*Offset));
  }

  if (isa<tile::PointerType>(Ptr.getType()))
    return PointerExprImage{Ptr, getAffineConstantExpr(0, Context), {}, {}};
  if (auto TensorTy = dyn_cast<RankedTensorType>(Ptr.getType())) {
    if (isa<tile::PointerType>(TensorTy.getElementType()))
      return PointerExprImage{Ptr, getAffineConstantExpr(0, Context),
                              rankedShape(Ptr.getType()), {}};
  }

  return failure();
}

static FailureOr<PresburgerAccessImage>
buildPresburgerAccessImage(AffineMap Map, ArrayRef<Value> Symbols,
                           ArrayRef<int64_t> Shape) {
  if (Map.getNumDims() != Shape.size() || Map.getNumSymbols() != Symbols.size())
    return failure();

  affine::FlatAffineRelation Relation;
  if (failed(affine::getRelationFromMap(Map, Relation)))
    return failure();

  unsigned SymbolOffset =
      Relation.getVarKindOffset(presburger::VarKind::Symbol);
  for (auto It : llvm::enumerate(Symbols))
    Relation.setValue(SymbolOffset + It.index(), It.value());

  unsigned DomainOffset =
      Relation.getVarKindOffset(presburger::VarKind::Domain);
  for (auto It : llvm::enumerate(Shape)) {
    int64_t Extent = It.value();
    if (ShapedType::isDynamic(Extent) || Extent <= 0)
      return failure();

    SmallVector<int64_t, 8> LowerBound(Relation.getNumCols(), 0);
    LowerBound[DomainOffset + It.index()] = 1;
    Relation.addInequality(LowerBound);

    SmallVector<int64_t, 8> UpperBound(Relation.getNumCols(), 0);
    UpperBound[DomainOffset + It.index()] = -1;
    UpperBound.back() = Extent - 1;
    Relation.addInequality(UpperBound);
  }

  affine::FlatAffineValueConstraints RangeImage = Relation.getRangeSet();
  return PresburgerAccessImage{std::move(Relation), std::move(RangeImage)};
}

static LogicalResult transposeAccessImage(AccessImage &Image,
                                          ArrayRef<int32_t> Order) {
  if (Order.empty())
    return success();
  if (Order.size() != Image.Shape.size())
    return failure();

  SmallVector<int64_t, 4> Shape;
  Shape.reserve(Order.size());
  for (int32_t Axis : Order) {
    if (Axis < 0 || static_cast<unsigned>(Axis) >= Image.Shape.size())
      return failure();
    Shape.push_back(Image.Shape[Axis]);
  }

  AffineMap Map = Image.AccessMap.getAffineMap();
  if (Order.size() != Map.getNumDims())
    return failure();

  SmallVector<AffineExpr, 4> DimReplacements(Order.size());
  for (auto It : llvm::enumerate(Order))
    DimReplacements[It.value()] =
        getAffineDimExpr(It.index(), Map.getContext());

  SmallVector<AffineExpr, 4> Results;
  Results.reserve(Map.getNumResults());
  for (AffineExpr Result : Map.getResults())
    Results.push_back(Result.replaceDims(DimReplacements));

  AffineMap NewMap = AffineMap::get(Order.size(), Map.getNumSymbols(), Results,
                                    Map.getContext());
  affine::AffineValueMap NewAccessMap;
  NewAccessMap.reset(NewMap, Image.AccessMap.getOperands());

  FailureOr<PresburgerAccessImage> Proof =
      buildPresburgerAccessImage(NewMap, Image.AccessMap.getOperands(), Shape);
  if (failed(Proof))
    return failure();

  Image.Shape = std::move(Shape);
  Image.AccessMap = std::move(NewAccessMap);
  Image.Proof = std::move(*Proof);
  return success();
}

static FailureOr<AccessImage> analyzeTilePointerImage(Operation &Op,
                                                      Value Ptr) {
  if (auto Trans = Ptr.getDefiningOp<tile::TransOp>()) {
    FailureOr<AccessImage> Image =
        analyzeTilePointerImage(Op, Trans.getSrc());
    if (failed(Image))
      return failure();
    if (failed(transposeAccessImage(*Image, Trans.getOrder())))
      return failure();
    return Image;
  }

  FailureOr<PointerExprImage> Offset = parsePointerExpr(Ptr);
  if (failed(Offset))
    return failure();

  Offset->Expr = simplifyAffineExpr(Offset->Expr, Offset->Shape.size(),
                                    Offset->Symbols.size());
  AffineMap Map = AffineMap::get(Offset->Shape.size(), Offset->Symbols.size(),
                                 Offset->Expr, Op.getContext());
  affine::AffineValueMap AccessMap;
  AccessMap.reset(Map, Offset->Symbols);

  FailureOr<PresburgerAccessImage> Proof =
      buildPresburgerAccessImage(Map, Offset->Symbols, Offset->Shape);
  if (failed(Proof))
    return failure();

  return AccessImage{&Op, Offset->Base, std::move(Offset->Shape),
                     std::move(AccessMap), std::move(*Proof)};
}

static bool haveSameRelationValues(const affine::FlatAffineRelation &A,
                                   const affine::FlatAffineRelation &B) {
  auto SameValues = [&](presburger::VarKind Kind) {
    return A.getMaybeValues(Kind).equals(B.getMaybeValues(Kind));
  };
  return SameValues(presburger::VarKind::Domain) &&
         SameValues(presburger::VarKind::Range) &&
         SameValues(presburger::VarKind::Symbol);
}

static bool accessRelationContains(const AccessImage &Superset,
                                   const AccessImage &Subset) {
  if (Superset.Base != Subset.Base)
    return false;
  affine::FlatAffineRelation SupersetRelation = Superset.Proof.Relation;
  affine::FlatAffineRelation SubsetRelation = Subset.Proof.Relation;
  if (SupersetRelation.getNumDomainDims() !=
          SubsetRelation.getNumDomainDims() ||
      SupersetRelation.getNumRangeDims() != SubsetRelation.getNumRangeDims())
    return false;
  if (SupersetRelation.getNumSymbolVars() > SubsetRelation.getNumSymbolVars())
    return false;
  if (SupersetRelation.getNumSymbolVars() < SubsetRelation.getNumSymbolVars())
    SupersetRelation.appendSymbolVar(SubsetRelation.getNumSymbolVars() -
                                     SupersetRelation.getNumSymbolVars());
  return SubsetRelation.isSubsetOf(SupersetRelation);
}

} // namespace

FailureOr<TileAccess> TileAccessAnalysis::getAccess(Value Ptr) const {
  if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
    return getAccess(Splat.getSrc());

  if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>()) {
    FailureOr<TileAccess> BaseAccess = getAccess(AddPtr.getPtr());
    if (failed(BaseAccess))
      return failure();
    return TileAccess{BaseAccess->Base, AddPtr.getOffset()};
  }

  if (auto Base = Ptr.getDefiningOp<tile::MakePtrOp>())
    return TileAccess{Base, Value()};

  return failure();
}

FailureOr<AccessImage> TileAccessAnalysis::getAccessImage(Operation &Op) const {
  Value Ptr = tileAccessPtr(Op);
  if (!Ptr)
    return failure();
  return analyzeTilePointerImage(Op, Ptr);
}

bool TileAccessAnalysis::isLocal(TileAccess Access) const {
  return Access.Base->hasAttr("tile.alloca");
}

bool TileAccessAnalysis::sameAddress(TileAccess Lhs, TileAccess Rhs) const {
  return Lhs.Base == Rhs.Base && Lhs.Offset == Rhs.Offset;
}

FailureOr<TileExprImage> analyzeTileExpr(Value Value) {
  FailureOr<TileExprImage> Parsed = parseTileExpr(Value);
  if (failed(Parsed))
    return failure();
  Parsed->Expr =
      simplifyAffineExpr(Parsed->Expr, Parsed->Shape.size(),
                         Parsed->Symbols.size());
  return Parsed;
}

FailureOr<PointerExprImage> analyzePointerExpr(Value Ptr) {
  FailureOr<PointerExprImage> Parsed = parsePointerExpr(Ptr);
  if (failed(Parsed))
    return failure();
  Parsed->Expr =
      simplifyAffineExpr(Parsed->Expr, Parsed->Shape.size(),
                         Parsed->Symbols.size());
  return Parsed;
}

bool sameAccessImage(const AccessImage &A, const AccessImage &B) {
  if (A.Base != B.Base)
    return false;
  if (!A.Proof.Relation.getSpace().isCompatible(B.Proof.Relation.getSpace()))
    return false;
  if (!haveSameRelationValues(A.Proof.Relation, B.Proof.Relation))
    return false;
  return A.Proof.Relation.isEqual(B.Proof.Relation);
}

std::optional<SmallVector<int32_t, 4>>
matchingTransposeOrder(const AccessImage &StoreImage,
                       const AccessImage &LoadImage) {
  if (StoreImage.Base != LoadImage.Base ||
      StoreImage.Shape.size() != LoadImage.Shape.size() ||
      StoreImage.Shape.size() < 2)
    return std::nullopt;

  unsigned Rank = StoreImage.Shape.size();
  SmallVector<int32_t, 4> Order;
  SmallVector<bool, 4> Used(Rank, false);

  std::function<std::optional<SmallVector<int32_t, 4>>(unsigned)> Search =
      [&](unsigned LoadAxis) -> std::optional<SmallVector<int32_t, 4>> {
    if (LoadAxis == Rank) {
      bool Identity = true;
      for (auto It : llvm::enumerate(Order))
        Identity &= static_cast<int32_t>(It.index()) == It.value();
      if (Identity)
        return std::nullopt;

      AccessImage Transposed = StoreImage;
      if (failed(transposeAccessImage(Transposed, Order)))
        return std::nullopt;
      if (!accessRelationContains(Transposed, LoadImage))
        return std::nullopt;
      return Order;
    }

    for (unsigned StoreAxis = 0; StoreAxis < Rank; ++StoreAxis) {
      if (Used[StoreAxis] ||
          StoreImage.Shape[StoreAxis] != LoadImage.Shape[LoadAxis])
        continue;
      Used[StoreAxis] = true;
      Order.push_back(StoreAxis);
      if (auto Result = Search(LoadAxis + 1))
        return Result;
      Order.pop_back();
      Used[StoreAxis] = false;
    }
    return std::nullopt;
  };

  return Search(0);
}

int64_t staticNumElements(ArrayRef<int64_t> Shape) {
  int64_t Result = 1;
  for (int64_t Dim : Shape) {
    if (ShapedType::isDynamic(Dim))
      return ShapedType::kDynamic;
    Result *= Dim;
  }
  return Result;
}

void AccessImage::print(raw_ostream &OS) const {
  OS << "tilelift access image\n";
  OS << "  op: ";
  Op->print(OS);
  OS << "\n  shape:";
  for (int64_t Extent : Shape)
    OS << " " << Extent;
  OS << "\n  access map: ";
  AccessMap.getAffineMap().print(OS);
  OS << "\n  relation:\n";
  Proof.Relation.print(OS);
  OS << "\n  range image:\n";
  Proof.RangeImage.print(OS);
  OS << "\n";
}

raw_ostream &operator<<(raw_ostream &OS, const AccessImage &Image) {
  Image.print(OS);
  return OS;
}

} // namespace tile_lift
