#ifndef TILE_LIFT_PASSES_H
#define TILE_LIFT_PASSES_H

#include "llvm/ADT/StringRef.h"

#include <memory>

namespace mlir {
class OpPassManager;
class Pass;
} // namespace mlir

namespace tile_lift {

std::unique_ptr<mlir::Pass> createTileExtractBlockPass();
std::unique_ptr<mlir::Pass> createTileLiftLiftReductionsPass();
std::unique_ptr<mlir::Pass> createTileLiftLowerToTileIRPass();

void registerTileLiftPasses();

void addTileLiftPipeline(mlir::OpPassManager &PM,
                         llvm::StringRef CPUifyMethod = "distribute-mincut");

} // namespace tile_lift

#endif // TILE_LIFT_PASSES_H
