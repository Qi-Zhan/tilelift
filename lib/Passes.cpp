#include "TileLift/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include "polygeist/Passes/Passes.h"

#include <memory>

using namespace mlir;

namespace tile_lift {

void registerTileLiftPasses() {
  static bool Registered = false;
  if (Registered)
    return;
  Registered = true;

  registerPass([] { return createTileExtractBlockPass(); });
  registerPass([] { return createTileLiftLiftReductionsPass(); });
  registerPass([] { return createTileLiftLowerToTileIRPass(); });
  registerPass([] { return createTileLiftMem2RegPass(); });
  registerPass([] { return createTileLiftConvToDotPass(); });
  registerPass([] { return createTileLiftRecognizeDotPass(); });
  registerPass([] { return createTileLiftRecognizeLoopReductionsPass(); });
  registerPass([] { return createTileLiftSLPVectorizePass(); });
  PassPipelineRegistration<> Pipeline(
      "tilelift-pipeline", "Run the TileLift pipeline",
      [](OpPassManager &PM) { addTileLiftPipeline(PM); });
}

void addTileLiftPipeline(OpPassManager &PM, StringRef CPUifyMethod) {
  PM.addPass(createTileExtractBlockPass());
  PM.addPass(createTileLiftLiftReductionsPass());
  PM.addPass(polygeist::createCPUifyPass(CPUifyMethod));
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createTileLiftLowerToTileIRPass());
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createTileLiftMem2RegPass());
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  // tilelift-conv-to-dot is registered for targeted experiments, but it should
  // not run in the default block-level lifting pipeline yet.
  // PM.addPass(createTileLiftConvToDotPass());
  // PM.addPass(createCanonicalizerPass());
  // PM.addPass(createCSEPass());
  PM.addPass(createTileLiftRecognizeDotPass());
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createTileLiftRecognizeLoopReductionsPass());
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createTileLiftSLPVectorizePass());
  PM.addPass(createTileLiftMem2RegPass());
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createSymbolDCEPass());
}

} // namespace tile_lift
