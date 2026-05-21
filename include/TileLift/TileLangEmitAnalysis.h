#ifndef TILE_LIFT_TILE_LANG_EMIT_ANALYSIS_H
#define TILE_LIFT_TILE_LANG_EMIT_ANALYSIS_H

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <string>

namespace tile_lift {

enum class TileLangStorageKind {
  GlobalArgument,
  SharedAllocation,
  LocalScalar,
  Unsupported
};

struct TileLangStoragePlan {
  TileLangStorageKind Kind = TileLangStorageKind::Unsupported;
  std::optional<int64_t> FlatSize;
  std::string Diagnostic;

  bool supported() const { return Kind != TileLangStorageKind::Unsupported; }
};

struct TileLangBinaryExprPlan {
  std::string Operator;
  std::string Diagnostic;

  bool supported() const { return !Operator.empty(); }
};

struct TileLangBinaryCallPlan {
  std::string Callee;
  std::string Diagnostic;

  bool supported() const { return !Callee.empty(); }
};

struct TileLangReduceLayoutEntry {
  mlir::Value Buffer;
  std::string Key;
  std::string Entry;
};

struct TileLangReduceLayoutPlan {
  bool Supported = false;
  std::string Diagnostic;
  mlir::SmallVector<TileLangReduceLayoutEntry, 2> Entries;
};

struct TileLangDotPlan {
  bool Supported = false;
  std::string Diagnostic;
  mlir::SmallVector<int64_t, 4> AShape;
  mlir::SmallVector<int64_t, 4> BShape;
  mlir::SmallVector<int64_t, 4> CShape;
  mlir::SmallVector<int64_t, 4> ResultShape;
  mlir::SmallVector<int64_t, 4> BatchShape;
  int64_t BatchSize = 1;
  int64_t M = 0;
  int64_t N = 0;
  int64_t K = 0;
};

struct TileLangCopyRegionPlan {
  bool Supported = false;
  std::string Region;
  std::string Diagnostic;
};

class TileLangEmitAnalysis {
public:
  TileLangStoragePlan analyzeStorage(tile::MakePtrOp Op) const;
  TileLangBinaryExprPlan analyzeXor(mlir::arith::XOrIOp Op) const;
  TileLangBinaryCallPlan analyzeSignedDiv(mlir::arith::DivSIOp Op) const;
  TileLangBinaryCallPlan analyzeSignedRem(mlir::arith::RemSIOp Op) const;
  TileLangDotPlan analyzeDot(tile::DotOp Op) const;
  TileLangCopyRegionPlan
  analyzeFlatCopyRegion(llvm::StringRef Base, llvm::StringRef FlatLength,
                        mlir::Type ElementType,
                        llvm::ArrayRef<int64_t> TileShape,
                        llvm::StringRef BaseOffset,
                        llvm::ArrayRef<std::string> Strides) const;

  TileLangReduceLayoutPlan
  analyzeReduceLayout(mlir::Value Src, llvm::StringRef SrcName,
                      mlir::Type SrcType, mlir::Value Dst,
                      llvm::StringRef DstName,
                      llvm::ArrayRef<int64_t> DstShape, unsigned Axis,
                      int64_t Threads) const;

  bool isBoolLike(mlir::Type Ty) const;

private:
  mlir::SmallVector<int64_t, 4> shape(mlir::Type Ty) const;
  std::optional<int64_t> staticFlatShape(mlir::DenseI64ArrayAttr Shape) const;
};

} // namespace tile_lift

#endif // TILE_LIFT_TILE_LANG_EMIT_ANALYSIS_H
