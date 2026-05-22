#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>

using namespace mlir;

namespace tile_lift {
namespace {

static bool isPolygeistNoop(Operation &Op, StringRef Type) {
  if (Op.getName().getStringRef() != "polygeist.noop")
    return false;
  auto Attr = Op.getAttrOfType<StringAttr>("polygeist.noop_type");
  return Attr && Attr.getValue() == Type;
}

static bool isAnyPolygeistNoop(Operation &Op) {
  return Op.getName().getStringRef() == "polygeist.noop";
}

static Block *parallelBody(Operation &Op) {
  if (auto Parallel = dyn_cast<affine::AffineParallelOp>(Op))
    return Parallel.getBody();
  if (auto Parallel = dyn_cast<scf::ParallelOp>(Op))
    return Parallel.getBody();
  return nullptr;
}

static void parallelIVs(Operation &Op, SmallVectorImpl<Value> &IVs) {
  if (auto Parallel = dyn_cast<affine::AffineParallelOp>(Op)) {
    IVs.append(Parallel.getIVs().begin(), Parallel.getIVs().end());
    return;
  }
  if (auto Parallel = dyn_cast<scf::ParallelOp>(Op)) {
    IVs.append(Parallel.getInductionVars().begin(),
               Parallel.getInductionVars().end());
    return;
  }
}

static std::string blockAxisName(unsigned Index) {
  if (Index < 3)
    return std::string(1, "xyz"[Index]);
  return std::to_string(Index);
}

static std::string blockArgumentName(unsigned Index) {
  return "block_" + blockAxisName(Index);
}

static tile::ProgramDim blockProgramDim(unsigned Index, Operation &ErrorOp) {
  switch (Index) {
  case 0:
    return tile::ProgramDim::X;
  case 1:
    return tile::ProgramDim::Y;
  case 2:
    return tile::ProgramDim::Z;
  default:
    ErrorOp.emitError("tilelift-extract-block only supports x/y/z block ids");
    std::exit(1);
  }
}

static bool hasDirectBlockNoop(Operation &Op) {
  Block *Body = parallelBody(Op);
  if (!Body)
    return false;
  for (Operation &Nested : Body->without_terminator()) {
    if (isPolygeistNoop(Nested, "gpu_kernel.block"))
      return true;
  }
  return false;
}

static bool isZeroConstant(Value V) {
  std::optional<int64_t> Value = getConstantIntValue(V);
  return Value && *Value == 0;
}

static bool isSingleBlockNoop(Operation &Op) {
  if (!isPolygeistNoop(Op, "gpu_kernel.block"))
    return false;
  if (Op.getNumOperands() != 3)
    return false;
  return llvm::all_of(Op.getOperands(), isZeroConstant);
}

static std::optional<SmallVector<int64_t, 4>>
constantTripShape(affine::AffineParallelOp Op) {
  AffineMap LowerMap = Op.getLowerBoundsMap();
  AffineMap UpperMap = Op.getUpperBoundsMap();
  if (LowerMap.getNumResults() != Op.getIVs().size() ||
      UpperMap.getNumResults() != Op.getIVs().size())
    return std::nullopt;

  SmallVector<int64_t, 4> Shape;
  ArrayRef<int64_t> Steps = Op.getSteps();
  if (Steps.size() != Op.getIVs().size())
    return std::nullopt;
  for (auto It : llvm::seq<unsigned>(0, Op.getIVs().size())) {
    auto Lower = LowerMap.getResult(It).dyn_cast<AffineConstantExpr>();
    auto Upper = UpperMap.getResult(It).dyn_cast<AffineConstantExpr>();
    if (!Lower || !Upper)
      return std::nullopt;
    int64_t Step = Steps[It];
    int64_t Distance = Upper.getValue() - Lower.getValue();
    if (Step <= 0 || Distance <= 0)
      return std::nullopt;
    Shape.push_back((Distance + Step - 1) / Step);
  }
  return Shape;
}

static std::optional<SmallVector<int64_t, 4>>
constantTripShape(scf::ParallelOp Op) {
  if (Op.getLowerBound().size() != Op.getInductionVars().size() ||
      Op.getUpperBound().size() != Op.getInductionVars().size() ||
      Op.getStep().size() != Op.getInductionVars().size())
    return std::nullopt;

  SmallVector<int64_t, 4> Shape;
  for (auto It : llvm::seq<unsigned>(0, Op.getInductionVars().size())) {
    std::optional<int64_t> Lower =
        getConstantIntValue(Op.getLowerBound()[It]);
    std::optional<int64_t> Upper =
        getConstantIntValue(Op.getUpperBound()[It]);
    std::optional<int64_t> Step = getConstantIntValue(Op.getStep()[It]);
    if (!Lower || !Upper || !Step)
      return std::nullopt;
    int64_t Distance = *Upper - *Lower;
    if (*Step <= 0 || Distance <= 0)
      return std::nullopt;
    Shape.push_back((Distance + *Step - 1) / *Step);
  }
  return Shape;
}

static std::optional<SmallVector<int64_t, 4>>
directThreadShape(Block &BlockBody) {
  for (Operation &Nested : BlockBody.without_terminator()) {
    Block *Body = parallelBody(Nested);
    if (!Body)
      continue;
    bool HasThreadNoop = false;
    for (Operation &Op : Body->without_terminator()) {
      if (!isPolygeistNoop(Op, "gpu_kernel.thread"))
        continue;
      HasThreadNoop = true;
      break;
    }
    if (!HasThreadNoop)
      continue;
    if (auto Parallel = dyn_cast<affine::AffineParallelOp>(Nested))
      return constantTripShape(Parallel);
    if (auto Parallel = dyn_cast<scf::ParallelOp>(Nested))
      return constantTripShape(Parallel);
  }
  return std::nullopt;
}

static std::optional<SmallVector<int64_t, 4>>
directThreadShapeAfter(Operation &Start) {
  Block *Parent = Start.getBlock();
  for (auto It = std::next(Start.getIterator()), End = Parent->end(); It != End;
       ++It) {
    Operation &Nested = *It;
    if (Nested.hasTrait<OpTrait::IsTerminator>())
      break;
    Block *Body = parallelBody(Nested);
    if (!Body)
      continue;
    bool HasThreadNoop = false;
    for (Operation &Op : Body->without_terminator()) {
      if (!isPolygeistNoop(Op, "gpu_kernel.thread"))
        continue;
      HasThreadNoop = true;
      break;
    }
    if (!HasThreadNoop)
      continue;
    if (auto Parallel = dyn_cast<affine::AffineParallelOp>(Nested))
      return constantTripShape(Parallel);
    if (auto Parallel = dyn_cast<scf::ParallelOp>(Nested))
      return constantTripShape(Parallel);
  }
  return std::nullopt;
}

static Operation *findBlockParallel(func::FuncOp Func) {
  Block &Entry = Func.getBody().front();
  for (Operation &Op : Entry.without_terminator()) {
    if (hasDirectBlockNoop(Op))
      return &Op;
  }
  return nullptr;
}

static Operation *findSingleBlockNoop(func::FuncOp Func) {
  Block &Entry = Func.getBody().front();
  for (Operation &Op : Entry.without_terminator()) {
    if (isSingleBlockNoop(Op))
      return &Op;
  }
  return nullptr;
}

static bool unwrapUnusedAsyncExecute(func::FuncOp Func) {
  bool Changed = false;
  SmallVector<async::ExecuteOp> AsyncOps;
  Func.walk([&](async::ExecuteOp Execute) {
    if (!Execute->use_empty())
      return;
    if (!Execute.getRegion().hasOneBlock())
      return;
    AsyncOps.push_back(Execute);
  });

  for (async::ExecuteOp Execute : AsyncOps) {
    Block &Body = Execute.getRegion().front();
    SmallVector<Operation *> ToMove;
    for (Operation &Op : Body.without_terminator())
      ToMove.push_back(&Op);
    for (Operation *Op : ToMove)
      Op->moveBefore(Execute);
    Execute.erase();
    Changed = true;
  }
  return Changed;
}

static void erasePolygeistNoops(func::FuncOp Func) {
  SmallVector<Operation *> Noops;
  Func.walk([&](Operation *Op) {
    if (isAnyPolygeistNoop(*Op))
      Noops.push_back(Op);
  });
  for (Operation *Op : Noops)
    Op->erase();
}

static void markPrefixDependency(Value V, Operation &BlockOp,
                                 llvm::SmallPtrSetImpl<Operation *> &Needed) {
  Operation *Def = V.getDefiningOp();
  if (!Def || Def->getBlock() != BlockOp.getBlock() ||
      !Def->isBeforeInBlock(&BlockOp))
    return;

  if (!Needed.insert(Def).second)
    return;
  for (Value Operand : Def->getOperands())
    markPrefixDependency(Operand, BlockOp, Needed);
}

static void collectNeededPrefixOps(Operation &BlockOp, Block &BlockBody,
                                   llvm::SmallPtrSetImpl<Operation *> &Needed) {
  for (Operation &Op : BlockBody.without_terminator()) {
    Op.walk([&](Operation *Nested) {
      for (Value Operand : Nested->getOperands())
        markPrefixDependency(Operand, BlockOp, Needed);
    });
  }
}

static void
collectNeededPrefixOpsAfter(Operation &BlockNoop,
                            llvm::SmallPtrSetImpl<Operation *> &Needed) {
  Block *Parent = BlockNoop.getBlock();
  for (auto It = std::next(BlockNoop.getIterator()), End = Parent->end();
       It != End; ++It) {
    Operation &Op = *It;
    if (Op.hasTrait<OpTrait::IsTerminator>())
      break;
    Op.walk([&](Operation *Nested) {
      for (Value Operand : Nested->getOperands())
        markPrefixDependency(Operand, BlockNoop, Needed);
    });
  }
}

static FailureOr<func::FuncOp>
cloneBlockProgram(func::FuncOp Func, Operation &BlockOp, SymbolTable &Symbols) {
  Block *BlockBody = parallelBody(BlockOp);
  if (!BlockBody)
    return failure();

  SmallVector<Value> BlockIVs;
  parallelIVs(BlockOp, BlockIVs);
  if (BlockIVs.empty())
    return Func.emitError("block parallel has no induction values");

  MLIRContext *Ctx = Func.getContext();
  SmallVector<Type> InputTypes;
  InputTypes.append(Func.getFunctionType().getInputs().begin(),
                    Func.getFunctionType().getInputs().end());

  std::string BlockName = (Func.getName() + "_block").str();
  if (Operation *Existing = Symbols.lookup(BlockName))
    Existing->erase();

  OpBuilder Builder(Func);
  Builder.setInsertionPointAfter(Func);
  auto BlockFunc = Builder.create<func::FuncOp>(
      Func.getLoc(), BlockName, FunctionType::get(Ctx, InputTypes, {}));
  for (NamedAttribute Attr : Func->getAttrs()) {
    StringRef Name = Attr.getName().getValue();
    if (Name == SymbolTable::getSymbolAttrName() || Name == "function_type")
      continue;
    BlockFunc->setAttr(Attr.getName(), Attr.getValue());
  }
  BlockFunc->setAttr("tile.extracted_block", UnitAttr::get(Ctx));
  BlockFunc->setAttr("tile.source_func",
                     SymbolRefAttr::get(Ctx, Func.getName()));
  if (std::optional<SmallVector<int64_t, 4>> ThreadShape =
          directThreadShape(*BlockBody)) {
    int64_t Threads = 1;
    for (int64_t Dim : *ThreadShape)
      Threads *= Dim;
    BlockFunc->setAttr("tile.block_shape",
                       Builder.getDenseI64ArrayAttr(*ThreadShape));
    BlockFunc->setAttr("tile.block_threads",
                       Builder.getI64IntegerAttr(Threads));
  }
  Block *Entry = BlockFunc.addEntryBlock();

  IRMapping Mapping;
  for (auto It : llvm::zip_equal(
           Func.getArguments(),
           Entry->getArguments().take_front(Func.getNumArguments())))
    Mapping.map(std::get<0>(It), std::get<1>(It));

  Builder.setInsertionPointToEnd(Entry);
  for (auto It : llvm::enumerate(BlockIVs)) {
    Value ProgramId =
        Builder
            .create<tile::GetProgramIdOp>(Func.getLoc(), Builder.getI32Type(),
                                          blockProgramDim(It.index(), BlockOp))
            .getResult();
    Value BlockId = ProgramId;
    if (It.value().getType().isIndex())
      BlockId = Builder.create<arith::IndexCastOp>(
          Func.getLoc(), Builder.getIndexType(), ProgramId);
    else if (It.value().getType() != ProgramId.getType()) {
      BlockOp.emitError("tilelift-extract-block unsupported block id type");
      std::exit(1);
    }
    BlockId.setLoc(NameLoc::get(
        StringAttr::get(Ctx, blockArgumentName(It.index())), BlockId.getLoc()));
    Mapping.map(It.value(), BlockId);
  }

  Block &OriginalEntry = Func.getBody().front();
  llvm::SmallPtrSet<Operation *, 32> NeededPrefixOps;
  collectNeededPrefixOps(BlockOp, *BlockBody, NeededPrefixOps);
  for (Operation &Op : OriginalEntry.without_terminator()) {
    if (&Op == &BlockOp)
      break;
    if (!NeededPrefixOps.contains(&Op))
      continue;
    Builder.clone(Op, Mapping);
  }
  for (Operation &Op : BlockBody->without_terminator()) {
    if (isPolygeistNoop(Op, "gpu_kernel.block"))
      continue;
    Builder.clone(Op, Mapping);
  }
  Builder.create<func::ReturnOp>(Func.getLoc());

  erasePolygeistNoops(BlockFunc);
  return BlockFunc;
}

static FailureOr<func::FuncOp>
cloneSingleBlockProgram(func::FuncOp Func, Operation &BlockNoop,
                        SymbolTable &Symbols) {
  MLIRContext *Ctx = Func.getContext();
  SmallVector<Type> InputTypes;
  InputTypes.append(Func.getFunctionType().getInputs().begin(),
                    Func.getFunctionType().getInputs().end());

  std::string BlockName = (Func.getName() + "_block").str();
  if (Operation *Existing = Symbols.lookup(BlockName))
    Existing->erase();

  OpBuilder Builder(Func);
  Builder.setInsertionPointAfter(Func);
  auto BlockFunc = Builder.create<func::FuncOp>(
      Func.getLoc(), BlockName, FunctionType::get(Ctx, InputTypes, {}));
  for (NamedAttribute Attr : Func->getAttrs()) {
    StringRef Name = Attr.getName().getValue();
    if (Name == SymbolTable::getSymbolAttrName() || Name == "function_type")
      continue;
    BlockFunc->setAttr(Attr.getName(), Attr.getValue());
  }
  BlockFunc->setAttr("tile.extracted_block", UnitAttr::get(Ctx));
  BlockFunc->setAttr("tile.source_func",
                     SymbolRefAttr::get(Ctx, Func.getName()));
  if (std::optional<SmallVector<int64_t, 4>> ThreadShape =
          directThreadShapeAfter(BlockNoop)) {
    int64_t Threads = 1;
    for (int64_t Dim : *ThreadShape)
      Threads *= Dim;
    BlockFunc->setAttr("tile.block_shape",
                       Builder.getDenseI64ArrayAttr(*ThreadShape));
    BlockFunc->setAttr("tile.block_threads",
                       Builder.getI64IntegerAttr(Threads));
  }

  Block *Entry = BlockFunc.addEntryBlock();
  IRMapping Mapping;
  for (auto It : llvm::zip_equal(
           Func.getArguments(),
           Entry->getArguments().take_front(Func.getNumArguments())))
    Mapping.map(std::get<0>(It), std::get<1>(It));

  Builder.setInsertionPointToEnd(Entry);
  Block &OriginalEntry = Func.getBody().front();
  llvm::SmallPtrSet<Operation *, 32> NeededPrefixOps;
  collectNeededPrefixOpsAfter(BlockNoop, NeededPrefixOps);
  for (Operation &Op : OriginalEntry.without_terminator()) {
    if (&Op == &BlockNoop)
      break;
    if (!NeededPrefixOps.contains(&Op))
      continue;
    Builder.clone(Op, Mapping);
  }

  for (auto It = std::next(BlockNoop.getIterator()), End = OriginalEntry.end();
       It != End; ++It) {
    Operation &Op = *It;
    if (Op.hasTrait<OpTrait::IsTerminator>())
      break;
    Builder.clone(Op, Mapping);
  }
  Builder.create<func::ReturnOp>(Func.getLoc());

  erasePolygeistNoops(BlockFunc);
  return BlockFunc;
}

static void replaceBlockProgramWithCall(func::FuncOp Func, Operation &BlockOp,
                                        func::FuncOp BlockFunc) {
  Block *BlockBody = parallelBody(BlockOp);

  SmallVector<Value> CallArgs;
  CallArgs.append(Func.getArguments().begin(), Func.getArguments().end());

  Operation *Terminator = BlockBody->getTerminator();
  SmallVector<Operation *> ToErase;
  for (Operation &Op : BlockBody->without_terminator())
    ToErase.push_back(&Op);

  OpBuilder Builder(Terminator);
  Builder.create<func::CallOp>(BlockOp.getLoc(), BlockFunc.getName(),
                               TypeRange(), CallArgs);

  for (Operation *Op : llvm::reverse(ToErase))
    Op->erase();
}

static void replaceSingleBlockProgramWithCall(func::FuncOp Func,
                                              Operation &BlockNoop,
                                              func::FuncOp BlockFunc) {
  SmallVector<Value> CallArgs;
  CallArgs.append(Func.getArguments().begin(), Func.getArguments().end());

  SmallVector<Operation *> ToErase;
  Block &Entry = Func.getBody().front();
  for (auto It = BlockNoop.getIterator(), End = Entry.end(); It != End; ++It) {
    Operation &Op = *It;
    if (Op.hasTrait<OpTrait::IsTerminator>())
      break;
    ToErase.push_back(&Op);
  }

  OpBuilder Builder(&BlockNoop);
  Builder.create<func::CallOp>(BlockNoop.getLoc(), BlockFunc.getName(),
                               TypeRange(), CallArgs);

  for (Operation *Op : llvm::reverse(ToErase))
    Op->erase();
}

class TileExtractBlockPass
    : public PassWrapper<TileExtractBlockPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileExtractBlockPass)

  TileExtractBlockPass() = default;
  TileExtractBlockPass(const TileExtractBlockPass &Other)
      : PassWrapper(Other) {
    RootFunction = Other.RootFunction;
  }
  explicit TileExtractBlockPass(StringRef Root) { RootFunction = Root.str(); }

  StringRef getArgument() const final { return "tilelift-extract-block"; }

  StringRef getDescription() const final {
    return "Extract a single CUDA block program from Polygeist GPU noop MLIR.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, arith::ArithDialect,
                    async::AsyncDialect,
                    func::FuncDialect, scf::SCFDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    ModuleOp Module = getOperation();
    SymbolTable Symbols(Module);

    bool Extracted = false;
    for (func::FuncOp Func :
         llvm::make_early_inc_range(Module.getOps<func::FuncOp>())) {
      if (Func.isDeclaration())
        continue;
      if (!RootFunction.empty() && Func.getSymName() != RootFunction)
        continue;
      unwrapUnusedAsyncExecute(Func);
      Operation *BlockOp = findBlockParallel(Func);
      if (BlockOp) {
        FailureOr<func::FuncOp> BlockFunc =
            cloneBlockProgram(Func, *BlockOp, Symbols);
        if (failed(BlockFunc)) {
          signalPassFailure();
          return;
        }
        replaceBlockProgramWithCall(Func, *BlockOp, *BlockFunc);
        Extracted = true;
        continue;
      }

      Operation *BlockNoop = findSingleBlockNoop(Func);
      if (!BlockNoop)
        continue;
      FailureOr<func::FuncOp> BlockFunc =
          cloneSingleBlockProgram(Func, *BlockNoop, Symbols);
      if (failed(BlockFunc)) {
        signalPassFailure();
        return;
      }
      replaceSingleBlockProgramWithCall(Func, *BlockNoop, *BlockFunc);
      Extracted = true;
    }

    if (!Extracted) {
      Module.emitError("tilelift-extract-block found no gpu_kernel.block noop");
      signalPassFailure();
    }
  }

private:
  Option<std::string> RootFunction{
      *this, "root",
      llvm::cl::desc("Only extract a block program from this function"),
      llvm::cl::init("")};
};

} // namespace

std::unique_ptr<Pass> createTileExtractBlockPass(StringRef RootFunction) {
  return std::make_unique<TileExtractBlockPass>(RootFunction);
}

} // namespace tile_lift
