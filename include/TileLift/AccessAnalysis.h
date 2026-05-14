#ifndef TILE_LIFT_ACCESS_ANALYSIS_H
#define TILE_LIFT_ACCESS_ANALYSIS_H

#include "TileLift/TileIR.h"

#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"

namespace tile_lift {

struct TileAccess {
  tile::MakePtrOp Base;
  mlir::Value Offset;
};

class TileAccessAnalysis {
public:
  explicit TileAccessAnalysis(mlir::Operation *Op) {}

  mlir::FailureOr<TileAccess> getAccess(mlir::Value Ptr) const;
  bool isLocal(TileAccess Access) const;
  bool sameAddress(TileAccess Lhs, TileAccess Rhs) const;
};

} // namespace tile_lift

#endif // TILE_LIFT_ACCESS_ANALYSIS_H
