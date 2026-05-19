#ifndef TILE_LIFT_TILE_LANG_PRINTER_H
#define TILE_LIFT_TILE_LANG_PRINTER_H

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace llvm {
class raw_ostream;
} // namespace llvm

namespace tile_lift {

bool printTileLangModule(mlir::ModuleOp Module, llvm::raw_ostream &OS);

} // namespace tile_lift

#endif // TILE_LIFT_TILE_LANG_PRINTER_H
