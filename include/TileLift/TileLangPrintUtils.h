#ifndef TILE_LIFT_TILE_LANG_PRINT_UTILS_H
#define TILE_LIFT_TILE_LANG_PRINT_UTILS_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/ArrayRef.h"

#include <optional>
#include <string>

namespace tile_lift {
namespace tilelang {

std::string attrToString(mlir::Attribute Attr);
std::string sanitize(llvm::StringRef Name);
mlir::Type elementType(mlir::Type Ty);
std::string tileLangType(mlir::Type Ty);
llvm::SmallVector<int64_t, 4> shape(mlir::Type Ty);
std::string shapeTuple(mlir::Type Ty);
std::optional<int64_t> staticFlatShape(mlir::DenseI64ArrayAttr ShapeAttr);
std::string indexList(llvm::ArrayRef<std::string> Indices);
void replaceAllInPlace(std::string &Text, llvm::StringRef From,
                       llvm::StringRef To);
void replaceTokenInPlace(std::string &Text, llvm::StringRef From,
                         llvm::StringRef To);
std::string valueLiteral(mlir::Value V);

} // namespace tilelang
} // namespace tile_lift

#endif // TILE_LIFT_TILE_LANG_PRINT_UTILS_H
