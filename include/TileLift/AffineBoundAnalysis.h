#ifndef TILE_LIFT_AFFINE_BOUND_ANALYSIS_H
#define TILE_LIFT_AFFINE_BOUND_ANALYSIS_H

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstdint>
#include <optional>

namespace tile_lift {

struct IntegerValueBounds {
  std::optional<int64_t> Lower;
  std::optional<int64_t> Upper;
};

using IntegerValueBoundLookup =
    llvm::function_ref<std::optional<IntegerValueBounds>(mlir::Value)>;

mlir::FailureOr<mlir::SmallVector<int64_t, 4>>
proveUniformAffineBound(mlir::AffineMap Map, mlir::ValueRange Operands,
                        IntegerValueBoundLookup LookupValueBounds);

mlir::FailureOr<mlir::SmallVector<int64_t, 4>>
computeMaxAffineBound(mlir::AffineMap Map, mlir::ValueRange Operands,
                      IntegerValueBoundLookup LookupValueBounds);

} // namespace tile_lift

#endif // TILE_LIFT_AFFINE_BOUND_ANALYSIS_H
