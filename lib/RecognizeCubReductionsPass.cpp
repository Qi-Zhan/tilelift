#include "TileLift/Passes.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Types.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

#include <memory>
#include <string>

using namespace mlir;

namespace tile_lift {
namespace {

static bool isUndef(Value V) {
  Operation *Def = V.getDefiningOp();
  return Def && Def->getName().getStringRef() == "llvm.mlir.undef";
}

static bool textMentionsCubBlockReduceStorage(StringRef Text) {
  return Text.contains("array<") && Text.contains(" x struct<(i8)>>") &&
         Text.contains(" x f32>");
}

static bool operationMentionsCubBlockReduceStorage(Operation *Op) {
  std::string Text;
  llvm::raw_string_ostream OS(Text);
  Op->print(OS);
  OS.flush();
  return textMentionsCubBlockReduceStorage(Text);
}

static bool looksLikeCubBlockReduceSum(scf::IfOp If) {
  if (!operationMentionsCubBlockReduceStorage(If))
    return false;

  unsigned AddCount = 0;
  unsigned LoadCount = 0;
  If.getThenRegion().walk([&](Operation *Op) {
    if (isa<arith::AddFOp>(Op))
      ++AddCount;
    if (Op->getName().getStringRef() == "llvm.load")
      ++LoadCount;
  });

  return AddCount >= 4 && LoadCount >= 4;
}

static bool isFloat32(Value V) {
  auto Ty = dyn_cast<FloatType>(V.getType());
  return Ty && Ty.getWidth() == 32;
}

static bool isCubRecoverablePartial(Value V) {
  if (!V || !isFloat32(V) || isUndef(V))
    return false;
  Operation *Def = V.getDefiningOp();
  if (!Def)
    return false;
  if (isa<arith::ConstantOp>(Def))
    return false;
  return !operationMentionsCubBlockReduceStorage(Def);
}

static Value findRecoverablePartialInput(scf::IfOp FinalReduce) {
  Block *Scope = FinalReduce->getBlock();
  if (!Scope)
    return {};

  for (Operation *Prev = FinalReduce->getPrevNode(); Prev;
       Prev = Prev->getPrevNode()) {
    if (operationMentionsCubBlockReduceStorage(Prev))
      continue;
    for (Value Result : llvm::reverse(Prev->getResults()))
      if (isCubRecoverablePartial(Result))
        return Result;
  }
  return {};
}

static Operation *topLevelOpInBlock(Operation *Op, Block *Scope) {
  Operation *Current = Op;
  while (Current && Current->getBlock() != Scope)
    Current = Current->getParentOp();
  return Current;
}

static void collectDependencies(Operation *Op, Block *Scope,
                                llvm::DenseSet<Operation *> &Keep) {
  if (!Op)
    return;

  Operation *Top = topLevelOpInBlock(Op, Scope);
  if (!Top || !Keep.insert(Top).second)
    return;

  Top->walk([&](Operation *Nested) {
    for (Value Operand : Nested->getOperands()) {
      Operation *Def = Operand.getDefiningOp();
      if (!Def)
        continue;
      Operation *DefTop = topLevelOpInBlock(Def, Scope);
      if (!DefTop || Keep.contains(DefTop))
        continue;
      collectDependencies(DefTop, Scope, Keep);
    }
  });
}

static Operation *createBlockReduceSum(OpBuilder &Builder, Location Loc,
                                       Value Input) {
  OperationState State(Loc, "tt.block.reduce");
  State.addOperands(Input);
  State.addTypes(Input.getType());
  State.addAttribute("mode", Builder.getStringAttr("bfly"));
  State.addRegion(std::make_unique<Region>());
  Operation *Reduce = Builder.create(State);

  Region &Combiner = Reduce->getRegion(0);
  auto *Body = new Block();
  Combiner.push_back(Body);
  Body->addArgument(Input.getType(), Loc);
  Body->addArgument(Input.getType(), Loc);

  OpBuilder::InsertionGuard Guard(Builder);
  Builder.setInsertionPointToEnd(Body);
  Value Sum = Builder.create<arith::AddFOp>(Loc, Body->getArgument(0),
                                            Body->getArgument(1));
  Builder.create<tile::ReduceReturnOp>(Loc, Sum);
  return Reduce;
}

static void eraseDeadTopLevelOps(Block *Scope,
                                 llvm::DenseSet<Operation *> &Keep) {
  SmallVector<Operation *, 32> ToErase;
  for (Operation &Op : *Scope) {
    if (Op.hasTrait<OpTrait::IsTerminator>())
      continue;
    if (Keep.contains(&Op))
      continue;
    ToErase.push_back(&Op);
  }

  for (Operation *Op : llvm::reverse(ToErase))
    Op->erase();
}

static bool rewriteCubBlockReduce(scf::IfOp If) {
  if (If->getNumResults() != 1 || !isFloat32(If.getResult(0)) ||
      !looksLikeCubBlockReduceSum(If))
    return false;

  Value Input = findRecoverablePartialInput(If);
  if (!Input)
    return false;

  Block *Scope = If->getBlock();
  OpBuilder Builder(If);
  Operation *Reduce = createBlockReduceSum(Builder, If.getLoc(), Input);
  If.getResult(0).replaceAllUsesWith(Reduce->getResult(0));

  llvm::DenseSet<Operation *> Keep;
  collectDependencies(Reduce, Scope, Keep);

  bool SeenIf = false;
  for (Operation &Op : *Scope) {
    if (&Op == If)
      SeenIf = true;
    else if (SeenIf)
      collectDependencies(&Op, Scope, Keep);
  }

  eraseDeadTopLevelOps(Scope, Keep);
  return true;
}

class TileLiftRecognizeCubReductionsPass
    : public PassWrapper<TileLiftRecognizeCubReductionsPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      TileLiftRecognizeCubReductionsPass)

  StringRef getArgument() const final {
    return "tilelift-recognize-cub-reductions";
  }

  StringRef getDescription() const final {
    return "Recognize CUB BlockReduce helper-object lowering idioms.";
  }

  void runOnOperation() final {
    SmallVector<scf::IfOp, 8> Candidates;
    getOperation().walk([&](Operation *Op) {
      if (Op->getName().getStringRef() == "scf.if")
        Candidates.push_back(cast<scf::IfOp>(Op));
    });

    for (scf::IfOp If : Candidates)
      (void)rewriteCubBlockReduce(If);
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftRecognizeCubReductionsPass() {
  return std::make_unique<TileLiftRecognizeCubReductionsPass>();
}

} // namespace tile_lift
