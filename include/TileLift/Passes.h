#ifndef TILE_LIFT_PASSES_H
#define TILE_LIFT_PASSES_H

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>

namespace mlir {
class OpPassManager;
class Pass;
} // namespace mlir

namespace llvm {
class raw_ostream;
} // namespace llvm

namespace tile_lift {

std::unique_ptr<mlir::Pass>
createTileExtractBlockPass(llvm::StringRef RootFunction = "");
std::unique_ptr<mlir::Pass> createTileLiftLiftReductionsPass();
std::unique_ptr<mlir::Pass> createTileLiftNormalizeScfWhilePass();
std::unique_ptr<mlir::Pass>
createTileLiftLowerToTileIRPass(int64_t DynamicThreadBound = 1024);
std::unique_ptr<mlir::Pass> createTileLiftSimplifyIndexArithPass();
std::unique_ptr<mlir::Pass> createTileLiftMem2RegPass();
std::unique_ptr<mlir::Pass> createTileLiftConvToDotPass();
std::unique_ptr<mlir::Pass> createTileLiftRecognizeDotPass();
std::unique_ptr<mlir::Pass> createTileLiftRecognizeCubReductionsPass();
std::unique_ptr<mlir::Pass> createTileLiftRecognizeLoopReductionsPass();
std::unique_ptr<mlir::Pass> createTileLiftSLPVectorizePass();
std::unique_ptr<mlir::Pass> createTileLiftAssignLayoutPass();
std::unique_ptr<mlir::Pass> createTileLiftScheduleReductionsPass();
std::unique_ptr<mlir::Pass> createTileLiftOptimizeTileIRPass();
std::unique_ptr<mlir::Pass> createTileLangPrintPass(llvm::raw_ostream &OS);
struct TritonPrintOptions {
  bool Autotune = true;
  unsigned NumWarps = 4;
  unsigned NumStages = 3;
};

std::unique_ptr<mlir::Pass>
createTritonPrintPass(llvm::raw_ostream &OS,
                      TritonPrintOptions Options = TritonPrintOptions{});

void registerTileLiftPasses();

void addTileLiftPipeline(mlir::OpPassManager &PM,
                         llvm::StringRef CPUifyMethod = "distribute-mincut",
                         llvm::StringRef ExtractRoot = "",
                         int64_t DynamicThreadBound = 1024);

} // namespace tile_lift

#endif // TILE_LIFT_PASSES_H
