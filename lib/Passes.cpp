#include "TileLift/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "polygeist/Passes/Passes.h"

#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

class TileLiftLowerToTileIRPass
    : public PassWrapper<TileLiftLowerToTileIRPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftLowerToTileIRPass)

  StringRef getArgument() const final { return "tilelift-lower-to-tile-ir"; }

  StringRef getDescription() const final {
    return "Lower IR to TileLift tile IR.";
  }

  void runOnOperation() final {}
};

} // namespace

std::unique_ptr<Pass> createTileLiftLowerToTileIRPass() {
  return std::make_unique<TileLiftLowerToTileIRPass>();
}

void addTileLiftPipeline(OpPassManager &PM, StringRef CPUifyMethod) {
  PM.addPass(createTileExtractBlockPass());
  PM.addPass(polygeist::createCPUifyPass(CPUifyMethod));
  PM.addPass(createTileLiftLowerToTileIRPass());
}

} // namespace tile_lift
