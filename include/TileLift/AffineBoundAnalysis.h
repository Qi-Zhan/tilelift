#ifndef TILE_LIFT_AFFINE_BOUND_ANALYSIS_H
#define TILE_LIFT_AFFINE_BOUND_ANALYSIS_H

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace tile_lift {

struct IntegerValueBounds {
  std::optional<int64_t> Lower;
  std::optional<int64_t> Upper;
};

using IntegerValueBoundLookup =
    llvm::function_ref<std::optional<IntegerValueBounds>(mlir::Value)>;

struct AffineBoundResult {
  mlir::AffineMap Map;
  llvm::SmallVector<mlir::Value, 4> Operands;
  bool RequiresRuntimeMask = false;
};

mlir::FailureOr<AffineBoundResult>
analyzeAffineBound(mlir::AffineMap Map, mlir::ValueRange Operands,
                   IntegerValueBoundLookup LookupValueBounds);

mlir::FailureOr<int64_t>
analyzeMaxTripCount(mlir::Value Lower, mlir::Value Upper, mlir::Value Step,
                    IntegerValueBoundLookup LookupValueBounds);

} // namespace tile_lift

#endif // TILE_LIFT_AFFINE_BOUND_ANALYSIS_H
