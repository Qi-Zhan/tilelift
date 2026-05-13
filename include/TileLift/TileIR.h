#ifndef TILE_LIFT_TILE_IR_H
#define TILE_LIFT_TILE_IR_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "TileLift/TileOpsDialect.h.inc"
#include "TileLift/TileOpsEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "TileLift/TileOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "TileLift/TileOps.h.inc"

#endif // TILE_LIFT_TILE_IR_H
