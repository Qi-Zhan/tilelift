#include "TileLift/TileIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "TileLift/TileOpsDialect.cpp.inc"

namespace tile_lift {
namespace tile {

static bool isScalarType(Type Ty) { return !isa<ShapedType>(Ty); }

static bool isScalarIntLike(Type Ty) {
  if (Ty.isIndex())
    return true;
  if (auto Int = dyn_cast<IntegerType>(Ty))
    return Int.isSignless();
  return false;
}

static Type pointeeValueType(Type PtrTy) {
  if (auto Ptr = dyn_cast<PointerType>(PtrTy))
    return Ptr.getPointeeType();

  auto Tensor = dyn_cast<RankedTensorType>(PtrTy);
  if (!Tensor)
    return {};
  auto Ptr = dyn_cast<PointerType>(Tensor.getElementType());
  if (!Ptr)
    return {};
  return RankedTensorType::get(Tensor.getShape(), Ptr.getPointeeType());
}

static Type maskTypeForPointer(Type PtrTy) {
  MLIRContext *Ctx = PtrTy.getContext();
  Type I1 = IntegerType::get(Ctx, 1);
  if (isa<PointerType>(PtrTy))
    return I1;

  auto Tensor = dyn_cast<RankedTensorType>(PtrTy);
  if (!Tensor || !isa<PointerType>(Tensor.getElementType()))
    return {};
  return RankedTensorType::get(Tensor.getShape(), I1);
}

static Type maskTypeForValue(Type ValueTy) {
  MLIRContext *Ctx = ValueTy.getContext();
  Type I1 = IntegerType::get(Ctx, 1);
  if (isScalarType(ValueTy))
    return I1;

  auto Tensor = dyn_cast<RankedTensorType>(ValueTy);
  if (!Tensor)
    return {};
  return RankedTensorType::get(Tensor.getShape(), I1);
}

static bool isScalarOrSameShapeIntLike(Type OffsetTy, Type ResultPtrTy) {
  if (isScalarIntLike(OffsetTy))
    return true;

  auto OffsetTensor = dyn_cast<RankedTensorType>(OffsetTy);
  auto ResultTensor = dyn_cast<RankedTensorType>(ResultPtrTy);
  if (!OffsetTensor || !ResultTensor)
    return false;
  return OffsetTensor.getShape() == ResultTensor.getShape() &&
         isScalarIntLike(OffsetTensor.getElementType());
}

void TileDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "TileLift/TileOpsTypes.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "TileLift/TileOps.cpp.inc"
      >();
}

Operation *TileDialect::materializeConstant(OpBuilder &Builder, Attribute Value,
                                            Type Ty, Location Loc) {
  return arith::ConstantOp::materialize(Builder, Value, Ty, Loc);
}

LogicalResult PointerType::verify(function_ref<InFlightDiagnostic()> EmitError,
                                  Type PointeeType) {
  if (!PointeeType)
    return EmitError() << "tile pointer requires a pointee type";
  if (::llvm::isa<ShapedType>(PointeeType))
    return EmitError() << "tile pointer pointee must be a scalar type";
  if (::llvm::isa<PointerType>(PointeeType))
    return EmitError() << "tile pointer cannot point to another tile pointer";
  return success();
}

LogicalResult AddPtrOp::verify() {
  Type PtrTy = getPtr().getType();
  Type OffsetTy = getOffset().getType();
  Type ResultTy = getResult().getType();

  if (auto Ptr = dyn_cast<PointerType>(PtrTy)) {
    if (auto ResultTensor = dyn_cast<RankedTensorType>(ResultTy)) {
      if (ResultTensor.getElementType() != Ptr)
        return emitOpError("tensor result element type must match scalar ptr");
      if (!isScalarOrSameShapeIntLike(OffsetTy, ResultTy))
        return emitOpError("offset must be scalar integer/index or match result "
                           "tensor shape");
      return success();
    }

    if (ResultTy != PtrTy)
      return emitOpError("scalar ptr result must match ptr operand type");
    if (!isScalarIntLike(OffsetTy))
      return emitOpError("scalar ptr offset must be scalar integer/index");
    return success();
  }

  if (ResultTy != PtrTy)
    return emitOpError("tensor ptr result must match ptr operand type");
  if (!isScalarOrSameShapeIntLike(OffsetTy, ResultTy))
    return emitOpError("offset must be scalar integer/index or match ptr tensor "
                       "shape");
  return success();
}

LogicalResult LoadOp::verify() {
  Type ExpectedResult = pointeeValueType(getPtr().getType());
  if (!ExpectedResult)
    return emitOpError("ptr must be a tile pointer or tensor of tile pointers");
  if (getResult().getType() != ExpectedResult)
    return emitOpError("result type must match ptr pointee type");

  if (Value Mask = getMask()) {
    Type ExpectedMask = maskTypeForPointer(getPtr().getType());
    if (Mask.getType() != ExpectedMask)
      return emitOpError("mask type must be i1 with ptr shape");
  }

  if (Value Other = getOther()) {
    if (Other.getType() != getResult().getType())
      return emitOpError("other type must match result type");
  }
  return success();
}

LogicalResult StoreOp::verify() {
  Type ExpectedValue = pointeeValueType(getPtr().getType());
  if (!ExpectedValue)
    return emitOpError("ptr must be a tile pointer or tensor of tile pointers");
  if (getValue().getType() != ExpectedValue)
    return emitOpError("value type must match ptr pointee type");

  if (Value Mask = getMask()) {
    Type ExpectedMask = maskTypeForPointer(getPtr().getType());
    if (Mask.getType() != ExpectedMask)
      return emitOpError("mask type must be i1 with ptr shape");
  }
  return success();
}

LogicalResult AtomicRMWOp::verify() {
  Type ExpectedValue = pointeeValueType(getPtr().getType());
  if (!ExpectedValue)
    return emitOpError("ptr must be a tile pointer or tensor of tile pointers");
  if (getValue().getType() != ExpectedValue)
    return emitOpError("value type must match ptr pointee type");
  if (getResult().getType() != ExpectedValue)
    return emitOpError("result type must match ptr pointee type");

  if (Value Mask = getMask()) {
    Type ExpectedMask = maskTypeForPointer(getPtr().getType());
    if (Mask.getType() != ExpectedMask)
      return emitOpError("mask type must be i1 with ptr shape");
  }
  return success();
}

LogicalResult CastOp::verify() {
  Type SrcTy = getSrc().getType();
  Type ResultTy = getResult().getType();
  auto SrcTensor = dyn_cast<RankedTensorType>(SrcTy);
  auto ResultTensor = dyn_cast<RankedTensorType>(ResultTy);
  if (!SrcTensor && !ResultTensor)
    return success();
  if (!SrcTensor || !ResultTensor)
    return emitOpError("cast cannot change scalar/tensor rank kind");
  if (SrcTensor.getShape() != ResultTensor.getShape())
    return emitOpError("cast cannot change tile shape");
  return success();
}

LogicalResult SelectOp::verify() {
  if (getTrueValue().getType() != getFalseValue().getType() ||
      getTrueValue().getType() != getResult().getType())
    return emitOpError("true, false, and result types must match");

  Type ExpectedCond = maskTypeForValue(getResult().getType());
  if (!ExpectedCond)
    return emitOpError("unsupported result type for select mask");
  if (getCond().getType() != ExpectedCond)
    return emitOpError("condition must be i1 with result shape");
  return success();
}

LogicalResult ExtractOp::verify() {
  auto SrcTy = cast<RankedTensorType>(getSrc().getType());
  auto ResultTy = cast<RankedTensorType>(getResult().getType());
  unsigned NumIndices = getIndices().size();

  if (NumIndices == 0)
    return emitOpError("requires at least one index");
  if (ResultTy.getRank() + NumIndices != static_cast<unsigned>(SrcTy.getRank()))
    return emitOpError(
        "result rank plus index count must equal source rank");
  if (SrcTy.getElementType() != ResultTy.getElementType())
    return emitOpError("source and result element types must match");

  for (unsigned Axis = 0; Axis < static_cast<unsigned>(ResultTy.getRank());
       ++Axis) {
    if (SrcTy.getDimSize(Axis) != ResultTy.getDimSize(Axis))
      return emitOpError("result shape must match source prefix shape");
  }
  return success();
}

LogicalResult InsertOp::verify() {
  auto ValueTy = cast<RankedTensorType>(getValue().getType());
  auto DestTy = cast<RankedTensorType>(getDest().getType());
  auto ResultTy = cast<RankedTensorType>(getResult().getType());
  unsigned NumIndices = getIndices().size();

  if (NumIndices == 0)
    return emitOpError("requires at least one index");
  if (DestTy != ResultTy)
    return emitOpError("destination and result types must match");
  if (ValueTy.getRank() + NumIndices !=
      static_cast<unsigned>(DestTy.getRank()))
    return emitOpError(
        "value rank plus index count must equal destination rank");
  if (ValueTy.getElementType() != DestTy.getElementType())
    return emitOpError("value and destination element types must match");

  for (unsigned Axis = 0; Axis < static_cast<unsigned>(ValueTy.getRank());
       ++Axis) {
    if (ValueTy.getDimSize(Axis) != DestTy.getDimSize(Axis))
      return emitOpError("value shape must match destination prefix shape");
  }
  return success();
}

static LogicalResult verifyScalarReduce(Operation *Op, OperandRange Operands,
                                        ResultRange Results, Region &Combiner,
                                        StringRef Mode) {
  if (Operands.empty())
    return Op->emitOpError("requires at least one source");
  if (Operands.size() != Results.size())
    return Op->emitOpError("requires the same number of sources and results");
  if (Mode.empty())
    return Op->emitOpError("requires a non-empty shuffle mode");
  if (!Combiner.hasOneBlock())
    return Op->emitOpError("requires a single-block combiner region");

  for (auto It : llvm::enumerate(Operands)) {
    Type SrcTy = It.value().getType();
    Type ResultTy = Results[It.index()].getType();
    if (SrcTy != ResultTy)
      return Op->emitOpError("source and result types must match");
    if (!isScalarType(SrcTy))
      return Op->emitOpError("sources and results must be scalar SPMD values");
  }

  Block &Body = Combiner.front();
  if (Body.getNumArguments() != Operands.size() * 2)
    return Op->emitOpError("combiner must take two values per source");
  for (auto It : llvm::enumerate(Operands)) {
    Type SrcTy = It.value().getType();
    if (Body.getArgument(It.index()).getType() != SrcTy ||
        Body.getArgument(It.index() + Operands.size()).getType() != SrcTy)
      return Op->emitOpError("combiner argument types must match sources");
  }

  auto Return = dyn_cast<ReduceReturnOp>(Body.getTerminator());
  if (!Return)
    return Op->emitOpError("combiner must terminate with tt.reduce.return");
  if (Return.getResult().size() != Results.size())
    return Op->emitOpError("combiner return count must match results");
  for (auto It : llvm::enumerate(Return.getResult())) {
    if (It.value().getType() != Results[It.index()].getType())
      return Op->emitOpError("combiner return types must match results");
  }
  return success();
}

LogicalResult WarpReduceOp::verify() {
  return verifyScalarReduce(*this, getOperands(), getResults(), getCombiner(),
                            getMode());
}

LogicalResult BlockReduceOp::verify() {
  return verifyScalarReduce(*this, getOperands(), getResults(), getCombiner(),
                            getMode());
}

} // namespace tile
} // namespace tile_lift

#define GET_TYPEDEF_CLASSES
#include "TileLift/TileOpsTypes.cpp.inc"

#include "TileLift/TileOpsEnums.cpp.inc"

#define GET_OP_CLASSES
#include "TileLift/TileOps.cpp.inc"
