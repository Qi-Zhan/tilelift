#include "TileLift/TileLangPrintUtils.h"

#include "TileLift/TileIR.h"

#include "mlir/IR/OperationSupport.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace tile_lift::tilelang {

std::string attrToString(Attribute Attr) {
  std::string Result;
  llvm::raw_string_ostream OS(Result);
  Attr.print(OS);
  return Result;
}

std::string sanitize(llvm::StringRef Name) {
  std::string Result;
  Result.reserve(Name.size());
  for (char C : Name) {
    if (llvm::isAlnum(C) || C == '_')
      Result.push_back(C);
    else
      Result.push_back('_');
  }
  if (Result.empty() || llvm::isDigit(Result.front()))
    Result.insert(Result.begin(), '_');
  return Result;
}

Type elementType(Type Ty) {
  if (auto Shaped = dyn_cast<ShapedType>(Ty))
    return Shaped.getElementType();
  if (auto Ptr = dyn_cast<tile::PointerType>(Ty))
    return Ptr.getPointeeType();
  return Ty;
}

std::string tileLangType(Type Ty) {
  Ty = elementType(Ty);
  if (Ty.isIndex() || Ty.isInteger(32))
    return "T.int32";
  if (Ty.isInteger(64))
    return "T.int64";
  if (Ty.isInteger(1))
    return "T.bool";
  if (Ty.isInteger(8))
    return "T.int8";
  if (Ty.isInteger(16))
    return "T.int16";
  if (Ty.isF32())
    return "T.float32";
  if (Ty.isF64())
    return "T.float64";
  if (Ty.isF16())
    return "T.float16";
  if (Ty.isBF16())
    return "T.bfloat16";
  return "T.int32";
}

llvm::SmallVector<int64_t, 4> shape(Type Ty) {
  llvm::SmallVector<int64_t, 4> Result;
  if (auto Shaped = dyn_cast<ShapedType>(Ty))
    llvm::append_range(Result, Shaped.getShape());
  return Result;
}

std::string shapeTuple(Type Ty) {
  llvm::SmallVector<std::string, 4> Dims;
  for (int64_t Dim : shape(Ty))
    Dims.push_back(Dim == ShapedType::kDynamic ? "N" : std::to_string(Dim));
  if (Dims.empty())
    return "()";
  if (Dims.size() == 1)
    return "(" + Dims.front() + ",)";
  return "(" + llvm::join(Dims, ", ") + ")";
}

std::optional<int64_t> staticFlatShape(DenseI64ArrayAttr ShapeAttr) {
  if (!ShapeAttr)
    return std::nullopt;
  int64_t Size = 1;
  for (int64_t Dim : ShapeAttr.asArrayRef()) {
    if (ShapedType::isDynamic(Dim) || Dim <= 0)
      return std::nullopt;
    Size *= Dim;
  }
  return Size;
}

std::string indexList(llvm::ArrayRef<std::string> Indices) {
  if (Indices.empty())
    return "";
  return llvm::join(Indices, ", ");
}

void replaceAllInPlace(std::string &Text, llvm::StringRef From,
                       llvm::StringRef To) {
  if (From.empty())
    return;
  size_t Pos = 0;
  while ((Pos = Text.find(From.str(), Pos)) != std::string::npos) {
    Text.replace(Pos, From.size(), To.str());
    Pos += To.size();
  }
}

static bool isIdentChar(char C) { return llvm::isAlnum(C) || C == '_'; }

void replaceTokenInPlace(std::string &Text, llvm::StringRef From,
                         llvm::StringRef To) {
  if (From.empty())
    return;
  size_t Pos = 0;
  std::string FromText = From.str();
  while ((Pos = Text.find(FromText, Pos)) != std::string::npos) {
    bool BeforeOk = Pos == 0 || !isIdentChar(Text[Pos - 1]);
    size_t End = Pos + From.size();
    bool AfterOk = End >= Text.size() || !isIdentChar(Text[End]);
    if (BeforeOk && AfterOk) {
      Text.replace(Pos, From.size(), To.str());
      Pos += To.size();
      continue;
    }
    Pos = End;
  }
}

std::string valueLiteral(Value V) {
  std::string Result;
  llvm::raw_string_ostream OS(Result);
  V.printAsOperand(OS, OpPrintingFlags().skipRegions());
  return sanitize(Result);
}

} // namespace tile_lift::tilelang
