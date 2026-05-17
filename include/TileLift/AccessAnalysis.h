#ifndef TILE_LIFT_ACCESS_ANALYSIS_H
#define TILE_LIFT_ACCESS_ANALYSIS_H

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

namespace tile_lift {

struct PresburgerAccessImage {
  mlir::affine::FlatAffineRelation Relation;
  mlir::affine::FlatAffineValueConstraints RangeImage;
};

struct TileExprImage {
  mlir::AffineExpr Expr;
  mlir::SmallVector<int64_t, 4> Shape;
  mlir::SmallVector<mlir::Value, 4> Symbols;
};

struct PointerExprImage {
  mlir::Value Base;
  mlir::AffineExpr Expr;
  mlir::SmallVector<int64_t, 4> Shape;
  mlir::SmallVector<mlir::Value, 4> Symbols;
};

struct AccessImage {
  mlir::Operation *Op;
  mlir::Value Base;
  mlir::SmallVector<int64_t, 4> Shape;
  mlir::affine::AffineValueMap AccessMap;
  PresburgerAccessImage Proof;

  void print(llvm::raw_ostream &OS) const;
};

struct TileAccess {
  tile::MakePtrOp Base;
  mlir::Value Offset;
};

class TileAccessAnalysis {
public:
  explicit TileAccessAnalysis(mlir::Operation *Op) {}

  mlir::FailureOr<TileAccess> getAccess(mlir::Value Ptr) const;
  mlir::FailureOr<AccessImage> getAccessImage(mlir::Operation &Op) const;
  bool isLocal(TileAccess Access) const;
  bool sameAddress(TileAccess Lhs, TileAccess Rhs) const;
};

mlir::FailureOr<TileExprImage> analyzeTileExpr(mlir::Value Value);
mlir::FailureOr<PointerExprImage> analyzePointerExpr(mlir::Value Ptr);
bool sameAccessImage(const AccessImage &A, const AccessImage &B);
std::optional<mlir::SmallVector<int32_t, 4>>
matchingTransposeOrder(const AccessImage &StoreImage,
                       const AccessImage &LoadImage);
int64_t staticNumElements(mlir::ArrayRef<int64_t> Shape);

llvm::raw_ostream &operator<<(llvm::raw_ostream &OS, const AccessImage &Image);

} // namespace tile_lift

#endif // TILE_LIFT_ACCESS_ANALYSIS_H
