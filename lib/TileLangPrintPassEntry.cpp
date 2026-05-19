#include "TileLift/Passes.h"
#include "TileLift/TileLangPrinter.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>

using namespace mlir;

namespace tile_lift {
namespace {

class TileLangPrintPass
    : public PassWrapper<TileLangPrintPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLangPrintPass)

  explicit TileLangPrintPass(raw_ostream &OS) : OS(OS) {}

  StringRef getArgument() const final { return "tile-print-tilelang"; }

  StringRef getDescription() const final {
    return "Print lifted tile IR as a scalarized TileLang program.";
  }

  void runOnOperation() final {
    if (!printTileLangModule(getOperation(), OS))
      signalPassFailure();
  }

private:
  raw_ostream &OS;
};

} // namespace

std::unique_ptr<Pass> createTileLangPrintPass(raw_ostream &OS) {
  return std::make_unique<TileLangPrintPass>(OS);
}

} // namespace tile_lift
