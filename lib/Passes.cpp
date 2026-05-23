#include "TileLift/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include "polygeist/Passes/Passes.h"

#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

struct TileLiftPipelineOptions
    : public PassPipelineOptions<TileLiftPipelineOptions> {
  Option<std::string> ExtractRoot{
      *this, "extract-root",
      llvm::cl::desc("Only extract a block program from this function"),
      llvm::cl::init("")};
  Option<int64_t> DynamicThreadBound{
      *this, "dynamic-thread-bound",
      llvm::cl::desc("Physical upper bound for one-dimensional dynamic thread "
                     "domains"),
      llvm::cl::init(1024)};
};

struct TileLiftOptimizeTileIRPass
    : PassWrapper<TileLiftOptimizeTileIRPass, OperationPass<ModuleOp>> {
  StringRef getArgument() const final { return "tilelift-optimize-tile-ir"; }

  StringRef getDescription() const final {
    return "Run fixed-point Tile IR optimization rounds";
  }

  void runOnOperation() final {
    ModuleOp Module = getOperation();
    constexpr unsigned MaxRounds = 10;

    bool Converged = false;
    for (unsigned RoundIndex = 0; RoundIndex < MaxRounds; ++RoundIndex) {
      OperationFingerPrint Before(Module);
      OpPassManager Round(ModuleOp::getOperationName(),
                          OpPassManager::Nesting::Implicit);
      addOptimizationRound(Round);
      if (failed(runPipeline(Round, Module))) {
        signalPassFailure();
        return;
      }
      OperationFingerPrint After(Module);
      if (Before == After) {
        Converged = true;
        break;
      }
    }

    if (!Converged)
      Module.emitWarning()
          << "tilelift-optimize-tile-ir did not converge after " << MaxRounds
          << " rounds";

  }

  void addOptimizationRound(OpPassManager &PM) {
    PM.addPass(createTileLiftMem2RegPass());
    PM.addPass(createCanonicalizerPass());
    PM.addPass(createCSEPass());
    PM.addPass(createTileLiftSLPVectorizePass());
    PM.addPass(createCanonicalizerPass());
    PM.addPass(createCSEPass());
    PM.addPass(createTileLiftRecognizeLoopReductionsPass());
    PM.addPass(createCanonicalizerPass());
    PM.addPass(createCSEPass());
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftOptimizeTileIRPass() {
  return std::make_unique<TileLiftOptimizeTileIRPass>();
}

void registerTileLiftPasses() {
  static bool Registered = false;
  if (Registered)
    return;
  Registered = true;

  registerPass([] { return createTileExtractBlockPass(); });
  registerPass([] { return createTileLiftLiftReductionsPass(); });
  registerPass([] { return createTileLiftNormalizeScfWhilePass(); });
  registerPass([] { return createTileLiftSimplifyIndexArithPass(); });
  registerPass([] { return createTileLiftLowerToTileIRPass(); });
  registerPass([] { return createTileLiftMem2RegPass(); });
  registerPass([] { return createTileLiftConvToDotPass(); });
  registerPass([] { return createTileLiftRecognizeDotPass(); });
  registerPass([] { return createTileLiftRecognizeCubReductionsPass(); });
  registerPass([] { return createTileLiftRecognizeLoopReductionsPass(); });
  registerPass([] { return createTileLiftSLPVectorizePass(); });
  registerPass([] { return createTileLiftAssignLayoutPass(); });
  registerPass([] { return createTileLiftScheduleReductionsPass(); });
  registerPass([] { return createTileLiftOptimizeTileIRPass(); });
  PassPipelineRegistration<TileLiftPipelineOptions> Pipeline(
      "tilelift-pipeline", "Run the TileLift pipeline",
      [](OpPassManager &PM, const TileLiftPipelineOptions &Options) {
        addTileLiftPipeline(PM, /*CPUifyMethod=*/"distribute-mincut",
                            Options.ExtractRoot, Options.DynamicThreadBound);
      });
}

void addTileLiftPipeline(OpPassManager &PM, StringRef CPUifyMethod,
                         StringRef ExtractRoot, int64_t DynamicThreadBound) {
  PM.addPass(createTileExtractBlockPass(ExtractRoot));
  PM.addPass(createTileLiftRecognizeCubReductionsPass());
  PM.addPass(createTileLiftLiftReductionsPass());
  PM.addPass(createTileLiftNormalizeScfWhilePass());
  PM.addPass(polygeist::createCPUifyPass(CPUifyMethod));
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createTileLiftSimplifyIndexArithPass());
  PM.addPass(createTileLiftLowerToTileIRPass(DynamicThreadBound));
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createTileLiftOptimizeTileIRPass());
  PM.addPass(createTileLiftRecognizeDotPass());
  PM.addPass(createTileLiftAssignLayoutPass());
  PM.addPass(createTileLiftScheduleReductionsPass());
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(createSymbolDCEPass());
}

} // namespace tile_lift
