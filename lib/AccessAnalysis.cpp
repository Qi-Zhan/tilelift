#include "TileLift/AccessAnalysis.h"

using namespace mlir;

namespace tile_lift {

FailureOr<TileAccess> TileAccessAnalysis::getAccess(Value Ptr) const {
  if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>()) {
    auto Base = AddPtr.getPtr().getDefiningOp<tile::MakePtrOp>();
    if (!Base)
      return failure();
    return TileAccess{Base, AddPtr.getOffset()};
  }

  if (auto Base = Ptr.getDefiningOp<tile::MakePtrOp>())
    return TileAccess{Base, Value()};

  return failure();
}

bool TileAccessAnalysis::isLocal(TileAccess Access) const {
  return !Access.Base->hasAttr("tile.source_arg");
}

bool TileAccessAnalysis::sameAddress(TileAccess Lhs, TileAccess Rhs) const {
  return Lhs.Base == Rhs.Base && Lhs.Offset == Rhs.Offset;
}

} // namespace tile_lift
