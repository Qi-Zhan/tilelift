#include "TileLift/Passes.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <string>

using namespace mlir;

namespace tile_lift {
namespace {

static std::string attrToString(Attribute Attr) {
  std::string Result;
  llvm::raw_string_ostream OS(Result);
  Attr.print(OS);
  return Result;
}

static std::string sanitize(StringRef Name) {
  std::string Result;
  Result.reserve(Name.size());
  for (char C : Name) {
    if (llvm::isAlnum(C) || C == '_')
      Result.push_back(C);
    else
      Result.push_back('_');
  }
  if (Result.empty() || llvm::isDigit(Result.front()))
    Result.insert(Result.begin(), '_');
  return Result;
}

static void replaceAllInPlace(std::string &Text, StringRef From, StringRef To) {
  if (From.empty())
    return;
  size_t Pos = 0;
  while ((Pos = Text.find(From.str(), Pos)) != std::string::npos) {
    Text.replace(Pos, From.size(), To.str());
    Pos += To.size();
  }
}

static std::string valueLiteral(Value V) {
  std::string Result;
  llvm::raw_string_ostream OS(Result);
  V.printAsOperand(OS, OpPrintingFlags().skipRegions());
  return sanitize(Result);
}

static Value memsetMemRefOperand(func::CallOp Call) {
  if (Call.getCallee() != "cudaMemsetAsync" || Call.getNumOperands() < 1)
    return {};

  Operation *PointerToMemRef = Call.getOperand(0).getDefiningOp();
  if (!PointerToMemRef ||
      PointerToMemRef->getName().getStringRef() != "polygeist.pointer2memref" ||
      PointerToMemRef->getNumOperands() != 1)
    return {};

  Operation *MemRefToPointer = PointerToMemRef->getOperand(0).getDefiningOp();
  if (!MemRefToPointer ||
      MemRefToPointer->getName().getStringRef() != "polygeist.memref2pointer" ||
      MemRefToPointer->getNumOperands() != 1)
    return {};

  return MemRefToPointer->getOperand(0);
}

static std::optional<int64_t> constantIntValue(Value V) {
  auto Constant = V.getDefiningOp<arith::ConstantOp>();
  if (!Constant)
    return std::nullopt;
  auto Int = dyn_cast<IntegerAttr>(Constant.getValue());
  if (!Int)
    return std::nullopt;
  return Int.getInt();
}

class TritonPrinter {
public:
  TritonPrinter(ModuleOp Module, raw_ostream &OS, TritonPrintOptions Options)
      : Module(Module), OS(OS), Options(Options) {}

  void print() {
    OS << "import torch\n";
    OS << "import triton\n";
    OS << "import triton.language as tl\n";
    OS << "from triton.language.extra import libdevice\n\n";

    assignGenericReduceNames();
    printGenericReduceHelpers();

    for (func::FuncOp Func : Module.getOps<func::FuncOp>()) {
      if (Func.isDeclaration() || Func->hasAttr("tile.extracted_block"))
        continue;
      printHost(Func);
      OS << "\n";
    }
  }

  bool failed() const { return Failed; }

private:
  struct WarpReduceValueInfo {
    int64_t Groups = 0;
    int64_t WarpSize = 32;
  };

  ModuleOp Module;
  raw_ostream &OS;
  TritonPrintOptions Options;
  DenseMap<Value, std::string> Names;
  DenseSet<Value> HostScalarValues;
  DenseMap<Operation *, std::string> GenericReduceNames;
  DenseMap<Value, WarpReduceValueInfo> WarpReduceValues;
  unsigned NextValueName;
  unsigned NextMaskName;
  unsigned NextReduceName = 0;
  bool Failed = false;

  void resetNames() {
    Names.clear();
    HostScalarValues.clear();
    WarpReduceValues.clear();
    NextValueName = 0;
    NextMaskName = 0;
  }

  std::string name(Value V) {
    auto It = Names.find(V);
    if (It != Names.end())
      return It->second;
    std::string Result = valueLiteral(V);
    Names[V] = Result;
    return Result;
  }

  void bind(Value V, StringRef Name) { Names[V] = Name.str(); }

  void markHostScalar(Value V) { HostScalarValues.insert(V); }

  bool isHostScalar(Value V) const { return HostScalarValues.contains(V); }

  bool isKernelScalarBlockArgument(Value V) const {
    auto Arg = dyn_cast<BlockArgument>(V);
    if (!Arg || isa<ShapedType>(Arg.getType()) ||
        isa<tile::PointerType>(Arg.getType()))
      return false;

    auto Func = dyn_cast_or_null<func::FuncOp>(Arg.getOwner()->getParentOp());
    return Func && Func->hasAttr("tile.extracted_block");
  }

  bool canElideKernelScalarCast(Value ResultValue, Value OperandValue) {
    if (!isKernelScalarBlockArgument(OperandValue))
      return false;
    Type ResultTy = getElementTypeOrSelf(ResultValue.getType());
    Type OperandTy = getElementTypeOrSelf(OperandValue.getType());
    return isa<FloatType>(ResultTy) == isa<FloatType>(OperandTy);
  }

  std::string freshValue() { return "v" + std::to_string(NextValueName++); }

  std::string freshMask() { return "mask" + std::to_string(NextMaskName++); }

  std::string resultName(Value V) {
    auto It = Names.find(V);
    if (It != Names.end())
      return It->second;
    std::string Result = freshValue();
    bind(V, Result);
    return Result;
  }

  std::optional<WarpReduceValueInfo> flatWarpReduceInfo(tile::ReduceOp Op) {
    auto Scope = Op->getAttrOfType<StringAttr>("tilelift.reduce.scope");
    if (!Scope || Scope.getValue() != "warp" || Op.getAxis() != 0)
      return std::nullopt;

    auto SrcTy = dyn_cast<RankedTensorType>(Op.getSrcs().front().getType());
    if (!SrcTy || SrcTy.getRank() != 1 || SrcTy.getDimSize(0) <= 32 ||
        SrcTy.getDimSize(0) % 32 != 0)
      return std::nullopt;

    for (Type ResultTy : Op.getResultTypes()) {
      if (isa<ShapedType>(ResultTy))
        return std::nullopt;
    }

    return WarpReduceValueInfo{/*Groups=*/SrcTy.getDimSize(0) / 32,
                               /*WarpSize=*/32};
  }

  unsigned axisNumber(tile::ProgramDim Axis) {
    return static_cast<unsigned>(Axis);
  }

  bool needsGenericReduce(tile::ReduceOp Op) {
    if (Op.getCombiner().empty())
      return false;
    if (Op.getNumOperands() != 1 || Op.getNumResults() != 1)
      return true;
    return reduceIntrinsic(Op).empty();
  }

  void assignGenericReduceNames() {
    GenericReduceNames.clear();
    NextReduceName = 0;
    Module.walk([&](tile::ReduceOp Reduce) {
      if (!needsGenericReduce(Reduce))
        return;
      GenericReduceNames[Reduce.getOperation()] =
          "_tilelift_reduce_" + std::to_string(NextReduceName++);
    });
  }

  void printGenericReduceHelpers() {
    if (GenericReduceNames.empty())
      return;

    SmallVector<tile::ReduceOp, 8> Reduces;
    Module.walk([&](tile::ReduceOp Reduce) {
      if (GenericReduceNames.contains(Reduce.getOperation()))
        Reduces.push_back(Reduce);
    });

    for (tile::ReduceOp Reduce : Reduces) {
      printGenericReduceHelper(Reduce, GenericReduceNames[Reduce.getOperation()]);
      OS << "\n";
    }
  }

  bool printPureCombinerOp(Operation &Op, StringRef Indent) {
    if (printScalarOperation(Op, Indent, /*Host=*/false))
      return true;
    if (auto If = dyn_cast<scf::IfOp>(Op))
      return printPureScfIf(If, Indent);
    return false;
  }

  bool printPureYieldRegion(Region &Region, StringRef Indent,
                            SmallVectorImpl<std::string> &Yields) {
    if (!llvm::hasSingleElement(Region))
      return false;
    Block &Body = Region.front();
    for (Operation &Op : Body.without_terminator()) {
      if (!printPureCombinerOp(Op, Indent))
        return false;
    }

    auto Yield = dyn_cast<scf::YieldOp>(Body.getTerminator());
    if (!Yield)
      return false;
    for (Value Operand : Yield.getOperands())
      Yields.push_back(name(Operand));
    return true;
  }

  bool printPureScfIf(scf::IfOp If, StringRef Indent) {
    if (If.getElseRegion().empty() || If.getNumResults() == 0)
      return false;

    SmallVector<std::string, 4> ThenValues;
    SmallVector<std::string, 4> ElseValues;
    if (!printPureYieldRegion(If.getThenRegion(), Indent, ThenValues) ||
        !printPureYieldRegion(If.getElseRegion(), Indent, ElseValues) ||
        ThenValues.size() != If.getNumResults() ||
        ElseValues.size() != If.getNumResults())
      return false;

    for (auto It : llvm::enumerate(If.getResults())) {
      std::string Result = freshValue();
      bind(It.value(), Result);
      OS << Indent << Result << " = tl.where(" << name(If.getCondition())
         << ", " << ThenValues[It.index()] << ", " << ElseValues[It.index()]
         << ")\n";
    }
    return true;
  }

  void printGenericReduceHelper(tile::ReduceOp Reduce, StringRef HelperName) {
    resetNames();

    OS << "@triton.jit\n";
    OS << "def " << HelperName << "(";
    SmallVector<std::string, 8> Args;
    unsigned Count = Reduce.getNumOperands();
    for (unsigned I = 0; I < Count; ++I)
      Args.push_back("lhs" + std::to_string(I));
    for (unsigned I = 0; I < Count; ++I)
      Args.push_back("rhs" + std::to_string(I));
    OS << llvm::join(Args, ", ") << "):\n";

    Block &Body = Reduce.getCombiner().front();
    if (Body.getNumArguments() != Args.size()) {
      OS << "    # unsupported reduce combiner argument count\n";
      Failed = true;
      resetNames();
      return;
    }
    for (auto It : llvm::enumerate(Body.getArguments()))
      bind(It.value(), Args[It.index()]);

    for (Operation &Op : Body.without_terminator()) {
      if (printPureCombinerOp(Op, "    "))
        continue;
      OS << "    # unsupported reduce combiner op: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
      Failed = true;
    }

    auto Return = dyn_cast<tile::ReduceReturnOp>(Body.getTerminator());
    if (!Return) {
      OS << "    # unsupported reduce combiner terminator\n";
      Failed = true;
      resetNames();
      return;
    }

    SmallVector<std::string, 4> Returns;
    for (Value Result : Return.getResult())
      Returns.push_back(name(Result));
    OS << "    return " << llvm::join(Returns, ", ") << "\n";
    resetNames();
  }

  std::string scalarArgType(Type Ty) {
    if (Ty.isIndex() || Ty.isInteger(32) || Ty.isInteger(64))
      return "";
    return "";
  }

  std::string tritonType(Type Ty) {
    Ty = getElementTypeOrSelf(Ty);
    if (Ty.isF32())
      return "tl.float32";
    if (Ty.isF16())
      return "tl.float16";
    if (Ty.isInteger(1))
      return "tl.int1";
    if (Ty.isInteger(8))
      return "tl.int8";
    if (Ty.isInteger(16))
      return "tl.int16";
    if (Ty.isInteger(32) || Ty.isIndex())
      return "tl.int32";
    if (Ty.isInteger(64))
      return "tl.int64";
    return "tl.float32";
  }

  std::string affineExpr(AffineExpr Expr, ArrayRef<std::string> Dims,
                         ArrayRef<std::string> Symbols) {
    if (auto Dim = Expr.dyn_cast<AffineDimExpr>())
      return Dims[Dim.getPosition()];
    if (auto Symbol = Expr.dyn_cast<AffineSymbolExpr>())
      return Symbols[Symbol.getPosition()];
    if (auto Constant = Expr.dyn_cast<AffineConstantExpr>())
      return std::to_string(Constant.getValue());
    if (auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>()) {
      std::string Lhs = affineExpr(Binary.getLHS(), Dims, Symbols);
      std::string Rhs = affineExpr(Binary.getRHS(), Dims, Symbols);
      switch (Binary.getKind()) {
      case AffineExprKind::Add:
        return "(" + Lhs + " + " + Rhs + ")";
      case AffineExprKind::Mul:
        return "(" + Lhs + " * " + Rhs + ")";
      case AffineExprKind::FloorDiv:
        return "(" + Lhs + " // " + Rhs + ")";
      case AffineExprKind::CeilDiv:
        return "tl.cdiv(" + Lhs + ", " + Rhs + ")";
      case AffineExprKind::Mod:
        return "(" + Lhs + " % " + Rhs + ")";
      default:
        return "<affine-expr>";
      }
    }
    return "<affine-expr>";
  }

  std::string affineMapResult(AffineMap Map, ValueRange Operands) {
    SmallVector<std::string, 4> Dims;
    SmallVector<std::string, 4> Symbols;
    for (unsigned I = 0; I < Map.getNumDims(); ++I)
      Dims.push_back(I < Operands.size() ? name(Operands[I])
                                          : ("dim" + std::to_string(I)));
    for (Value Operand : Operands.drop_front(Map.getNumDims()))
      Symbols.push_back(name(Operand));
    while (Symbols.size() < Map.getNumSymbols())
      Symbols.push_back("sym" + std::to_string(Symbols.size()));
    if (Map.getNumResults() == 0)
      return "0";
    SmallVector<std::string, 4> Results;
    for (AffineExpr Result : Map.getResults())
      Results.push_back(affineExpr(Result, Dims, Symbols));
    return Results.size() == 1 ? Results.front()
                               : ("max(" + llvm::join(Results, ", ") + ")");
  }

  std::string affineMapUpperBound(AffineMap Map, ValueRange Operands) {
    if (Map.getNumResults() <= 1)
      return affineMapResult(Map, Operands);

    SmallVector<std::string, 4> Dims;
    SmallVector<std::string, 4> Symbols;
    for (unsigned I = 0; I < Map.getNumDims(); ++I)
      Dims.push_back(I < Operands.size() ? name(Operands[I])
                                          : ("dim" + std::to_string(I)));
    for (Value Operand : Operands.drop_front(Map.getNumDims()))
      Symbols.push_back(name(Operand));
    while (Symbols.size() < Map.getNumSymbols())
      Symbols.push_back("sym" + std::to_string(Symbols.size()));

    SmallVector<std::string, 4> Results;
    for (AffineExpr Result : Map.getResults())
      Results.push_back(affineExpr(Result, Dims, Symbols));
    return "min(" + llvm::join(Results, ", ") + ")";
  }

  std::string binaryKind(StringRef Kind) {
    return llvm::StringSwitch<std::string>(Kind)
        .Case("arith.addf", "+")
        .Case("arith.addi", "+")
        .Case("arith.subf", "-")
        .Case("arith.subi", "-")
        .Case("arith.mulf", "*")
        .Case("arith.muli", "*")
        .Case("arith.divf", "/")
        .Case("arith.divsi", "//")
        .Case("arith.maximumf", "max")
        .Default("");
  }

  std::string constantLiteral(Attribute Value) {
    if (auto Int = dyn_cast<IntegerAttr>(Value))
      return std::to_string(Int.getInt());
    if (auto Float = dyn_cast<FloatAttr>(Value)) {
      const APFloat &APF = Float.getValue();
      if (APF.isInfinity())
        return APF.isNegative() ? "-float(\"inf\")" : "float(\"inf\")";
      std::string Result;
      llvm::raw_string_ostream OS(Result);
      APF.print(OS);
      OS.flush();
      while (!Result.empty() && isspace(static_cast<unsigned char>(Result.back())))
        Result.pop_back();
      if (Result.find_first_of(".eE") == std::string::npos)
        Result += ".0";
      return Result;
    }
    return attrToString(Value);
  }

  std::string undefLiteral(Type Ty) {
    Ty = getElementTypeOrSelf(Ty);
    if (Ty.isInteger(1))
      return "False";
    if (Ty.isIndex() || Ty.isIntOrIndex())
      return "0";
    if (isa<FloatType>(Ty))
      return "0.0";
    return "0";
  }

  std::optional<unsigned> dynamicBlockArg(func::FuncOp BlockFunc) {
    std::optional<unsigned> ArgIndex;
    WalkResult Result = BlockFunc.walk([&](tile::MakeRangeOp Range) {
      auto Attr = Range->getAttrOfType<IntegerAttr>("tile.dynamic_bound_arg");
      if (!Attr)
        return WalkResult::advance();
      unsigned Index = static_cast<unsigned>(Attr.getInt());
      if (ArgIndex && *ArgIndex != Index)
        return WalkResult::interrupt();
      ArgIndex = Index;
      return WalkResult::advance();
    });
    if (Result.wasInterrupted())
      return std::nullopt;
    return ArgIndex;
  }

  std::string blockTileSize(func::FuncOp BlockFunc) {
    if (std::optional<unsigned> ArgIndex = dynamicBlockArg(BlockFunc))
      return "triton.next_power_of_2(arg" + std::to_string(*ArgIndex) + ")";

    int64_t Size = 1;
    WalkResult Result = BlockFunc.walk([&](Operation *Op) {
      auto Shape = Op->getAttrOfType<ArrayAttr>("shape");
      if (!Shape || Shape.empty())
        return WalkResult::advance();
      for (Attribute Attr : Shape) {
        if (auto Int = dyn_cast<IntegerAttr>(Attr))
          Size *= Int.getInt();
      }
      return WalkResult::interrupt();
    });
    return std::to_string(Result.wasInterrupted() ? Size : 128);
  }

  std::optional<int64_t> staticLaneExtent(func::FuncOp BlockFunc) {
    std::optional<int64_t> Extent;
    BlockFunc.walk([&](tile::MakeRangeOp Range) {
      int64_t Start = Range.getStartAttr().getValue().getSExtValue();
      int64_t End = Range.getEndAttr().getValue().getSExtValue();
      if (End <= Start)
        return;
      if (!Extent)
        Extent = End - Start;
    });
    return Extent;
  }

  std::optional<std::string>
  stripGridLaneFactor(AffineExpr Expr, ArrayRef<std::string> Dims,
                      ArrayRef<std::string> Symbols, int64_t LaneExtent) {
    auto Binary = Expr.dyn_cast<AffineBinaryOpExpr>();
    if (!Binary || Binary.getKind() != AffineExprKind::Mul)
      return std::nullopt;

    if (auto Rhs = Binary.getRHS().dyn_cast<AffineConstantExpr>()) {
      if (Rhs.getValue() == LaneExtent)
        return affineExpr(Binary.getLHS(), Dims, Symbols);
    }
    if (auto Lhs = Binary.getLHS().dyn_cast<AffineConstantExpr>()) {
      if (Lhs.getValue() == LaneExtent)
        return affineExpr(Binary.getRHS(), Dims, Symbols);
    }
    return std::nullopt;
  }

  std::optional<unsigned> sourceArgFromPointer(Value Ptr) {
    if (auto AddPtr = Ptr.getDefiningOp<tile::AddPtrOp>())
      return sourceArgFromPointer(AddPtr.getPtr());
    if (auto Splat = Ptr.getDefiningOp<tile::SplatOp>())
      return sourceArgFromPointer(Splat.getSrc());
    if (auto MakePtr = Ptr.getDefiningOp<tile::MakePtrOp>()) {
      if (auto SourceArg =
              MakePtr->getAttrOfType<IntegerAttr>("tile.source_arg"))
        return static_cast<unsigned>(SourceArg.getInt());
    }
    auto Arg = dyn_cast<BlockArgument>(Ptr);
    if (!Arg || !isa<tile::PointerType>(Arg.getType()))
      return std::nullopt;
    auto Func = dyn_cast_or_null<func::FuncOp>(Arg.getOwner()->getParentOp());
    if (!Func || !Func->hasAttr("tile.extracted_block"))
      return std::nullopt;
    return Arg.getArgNumber();
  }

  SmallVector<std::string, 4> autotuneRestoreArgs(func::FuncOp BlockFunc) {
    DenseSet<unsigned> WrittenArgs;
    BlockFunc.walk([&](Operation *Op) {
      if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
        if (std::optional<unsigned> Source = sourceArgFromPointer(Store.getPtr()))
          WrittenArgs.insert(*Source);
        return;
      }
      if (auto Atomic = dyn_cast<tile::AtomicRMWOp>(Op)) {
        if (std::optional<unsigned> Source =
                sourceArgFromPointer(Atomic.getPtr()))
          WrittenArgs.insert(*Source);
      }
    });

    SmallVector<unsigned, 4> RestoreIndices;
    for (unsigned Arg : WrittenArgs)
      RestoreIndices.push_back(Arg);
    llvm::sort(RestoreIndices);

    SmallVector<std::string, 4> RestoreArgs;
    for (unsigned Arg : RestoreIndices)
      RestoreArgs.push_back("\"arg" + std::to_string(Arg) + "\"");
    return RestoreArgs;
  }

  void printKernelHeader(func::FuncOp HostFunc, func::FuncOp BlockFunc) {
    if (Options.Autotune) {
      OS << "@triton.autotune(\n";
      OS << "    configs=[\n";
      OS << "        triton.Config({}, num_warps=4, num_stages=3),\n";
      OS << "        triton.Config({}, num_warps=8, num_stages=3),\n";
      OS << "        triton.Config({}, num_warps=4, num_stages=4),\n";
      OS << "        triton.Config({}, num_warps=8, num_stages=4),\n";
      OS << "    ],\n";
      OS << "    key=[],\n";
      SmallVector<std::string, 4> RestoreArgs = autotuneRestoreArgs(BlockFunc);
      if (!RestoreArgs.empty())
        OS << "    restore_value=[" << llvm::join(RestoreArgs, ", ") << "],\n";
      OS << ")\n";
    }
    OS << "@triton.jit\n";
    OS << "def " << sanitize(HostFunc.getSymName()) << "_kernel(";
    SmallVector<std::string, 8> Args;
    for (auto It : llvm::enumerate(HostFunc.getArguments())) {
      std::string ArgName = "arg" + std::to_string(It.index());
      Args.push_back(ArgName + scalarArgType(It.value().getType()));
    }
    Args.push_back("BLOCK: tl.constexpr");
    OS << llvm::join(Args, ", ") << "):\n";
  }

  void printHost(func::FuncOp Func) {
    resetNames();

    Operation *Launch = nullptr;
    func::CallOp LaunchCall;
    for (Operation &Op : Func.getBody().front().without_terminator()) {
      if (auto Call = dyn_cast<func::CallOp>(Op)) {
        func::FuncOp BlockFunc = Module.lookupSymbol<func::FuncOp>(
            Call.getCallee());
        if (BlockFunc && BlockFunc->hasAttr("tile.extracted_block")) {
          LaunchCall = Call;
          break;
        }
      }

      auto Parallel = dyn_cast<affine::AffineParallelOp>(Op);
      if (Parallel) {
        for (Operation &Nested : Parallel.getBody()->without_terminator()) {
          if (auto Call = dyn_cast<func::CallOp>(Nested)) {
            Launch = Parallel.getOperation();
            LaunchCall = Call;
            break;
          }
        }
      } else if (auto ScfParallel = dyn_cast<scf::ParallelOp>(Op)) {
        for (Operation &Nested : ScfParallel.getBody()->without_terminator()) {
          if (auto Call = dyn_cast<func::CallOp>(Nested)) {
            Launch = ScfParallel.getOperation();
            LaunchCall = Call;
            break;
          }
        }
      }
      if (LaunchCall)
        break;
    }

    if (!LaunchCall) {
      OS << "# unsupported host function: " << Func.getSymName() << "\n";
      return;
    }

    func::FuncOp BlockFunc =
        Module.lookupSymbol<func::FuncOp>(LaunchCall.getCallee());
    if (!BlockFunc) {
      OS << "# missing extracted block function: " << LaunchCall.getCallee()
         << "\n";
      return;
    }

    bindBlockArguments(BlockFunc, LaunchCall);

    printKernelHeader(Func, BlockFunc);
    bindHostArguments(Func);
    bindBlockArguments(BlockFunc, LaunchCall);
    printBlockBody(BlockFunc);
    printLauncher(Func, Launch, LaunchCall, BlockFunc);
  }

  void bindHostArguments(func::FuncOp Func) {
    for (auto It : llvm::enumerate(Func.getArguments()))
      bind(It.value(), "arg" + std::to_string(It.index()));
  }

  void bindBlockArguments(func::FuncOp BlockFunc, func::CallOp Call) {
    for (auto It : llvm::enumerate(BlockFunc.getArguments())) {
      if (It.index() >= Call.getNumOperands())
        continue;
      Value Operand = Call.getOperand(It.index());
      if (isa<tile::PointerType>(It.value().getType()) &&
          Operand.getDefiningOp<tile::MakePtrOp>()) {
        bind(It.value(), "arg" + std::to_string(It.index()));
        continue;
      }
      bind(It.value(), name(Operand));
    }
  }

  void printPrefix(func::FuncOp Func, Operation *Launch) {
    for (Operation &Op : Func.getBody().front().without_terminator()) {
      if (&Op == Launch)
        break;
      if (printScalarOperation(Op, "    ", /*Host=*/true))
        continue;
      OS << "    # unsupported prefix: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
    }
  }

  bool printScalarOperation(Operation &Op, StringRef Indent, bool Host) {
    if (auto Constant = dyn_cast<arith::ConstantOp>(Op)) {
      std::string Result = freshValue();
      bind(Constant.getResult(), Result);
      if (!isa<ShapedType>(Constant.getType()))
        markHostScalar(Constant.getResult());
      OS << Indent << Result << " = " << constantLiteral(Constant.getValue())
         << "\n";
      return true;
    }
    if (auto Undef = dyn_cast<LLVM::UndefOp>(Op)) {
      std::string Result = freshValue();
      bind(Undef.getResult(), Result);
      OS << Indent << Result << " = " << undefLiteral(Undef.getType()) << "\n";
      return true;
    }
    if (auto Cast = dyn_cast<arith::IndexCastOp>(Op)) {
      std::string Result = freshValue();
      bind(Cast.getResult(), Result);
      if (Host)
        OS << Indent << Result << " = int(" << name(Cast.getIn()) << ")\n";
      else
        OS << Indent << Result << " = " << name(Cast.getIn()) << "\n";
      if (Host || isHostScalar(Cast.getIn()))
        markHostScalar(Cast.getResult());
      return true;
    }
    if (auto Cast = dyn_cast<arith::ExtSIOp>(Op)) {
      return printCast(Cast.getOut(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    }
    if (auto Cast = dyn_cast<arith::ExtUIOp>(Op)) {
      return printCast(Cast.getOut(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    }
    if (auto Cast = dyn_cast<arith::TruncIOp>(Op)) {
      return printCast(Cast.getOut(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    }
    if (auto Cast = dyn_cast<arith::ExtFOp>(Op))
      return printCast(Cast.getResult(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    if (auto Cast = dyn_cast<arith::TruncFOp>(Op))
      return printCast(Cast.getResult(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    if (auto Cast = dyn_cast<arith::SIToFPOp>(Op))
      return printCast(Cast.getOut(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    if (auto Cast = dyn_cast<arith::FPToSIOp>(Op))
      return printCast(Cast.getOut(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    if (auto Cast = dyn_cast<arith::FPToUIOp>(Op))
      return printCast(Cast.getOut(), Cast.getIn(), name(Cast.getIn()),
                       tritonType(Cast.getType()), Indent, Host);
    if (auto Cast = dyn_cast<arith::BitcastOp>(Op))
      return printBitcast(Cast.getResult(), name(Cast.getIn()),
                          tritonType(Cast.getType()), Indent, Host);
    if (auto Add = dyn_cast<arith::AddIOp>(Op))
      return printBinary(Add.getResult(), name(Add.getLhs()), "+",
                         name(Add.getRhs()), Indent);
    if (auto Add = dyn_cast<arith::AddFOp>(Op))
      return printBinary(Add.getResult(), name(Add.getLhs()), "+",
                         name(Add.getRhs()), Indent);
    if (auto Sub = dyn_cast<arith::SubIOp>(Op))
      return printBinary(Sub.getResult(), name(Sub.getLhs()), "-",
                         name(Sub.getRhs()), Indent);
    if (auto Sub = dyn_cast<arith::SubFOp>(Op))
      return printBinary(Sub.getResult(), name(Sub.getLhs()), "-",
                         name(Sub.getRhs()), Indent);
    if (auto Mul = dyn_cast<arith::MulIOp>(Op))
      return printBinary(Mul.getResult(), name(Mul.getLhs()), "*",
                         name(Mul.getRhs()), Indent);
    if (auto Mul = dyn_cast<arith::MulFOp>(Op))
      return printBinary(Mul.getResult(), name(Mul.getLhs()), "*",
                         name(Mul.getRhs()), Indent);
    if (auto Div = dyn_cast<arith::DivSIOp>(Op))
      return printBinary(Div.getResult(), name(Div.getLhs()), "//",
                         name(Div.getRhs()), Indent);
    if (auto Div = dyn_cast<arith::DivUIOp>(Op))
      return printBinary(Div.getResult(), name(Div.getLhs()), "//",
                         name(Div.getRhs()), Indent);
    if (auto Div = dyn_cast<arith::DivFOp>(Op)) {
      std::string Result = freshValue();
      bind(Div.getResult(), Result);
      OS << Indent << Result << " = libdevice.fast_dividef("
         << name(Div.getLhs()) << ", " << name(Div.getRhs()) << ")\n";
      return true;
    }
    if (auto Div = dyn_cast<arith::FloorDivSIOp>(Op))
      return printBinary(Div.getResult(), name(Div.getLhs()), "//",
                         name(Div.getRhs()), Indent);
    if (auto Max = dyn_cast<arith::MaximumFOp>(Op)) {
      std::string Result = freshValue();
      bind(Max.getResult(), Result);
      OS << Indent << Result << " = tl.maximum(" << name(Max.getLhs()) << ", "
         << name(Max.getRhs()) << ")\n";
      return true;
    }
    if (auto Max = dyn_cast<arith::MaxSIOp>(Op)) {
      std::string Result = freshValue();
      bind(Max.getResult(), Result);
      OS << Indent << Result << " = tl.maximum(" << name(Max.getLhs()) << ", "
         << name(Max.getRhs()) << ")\n";
      return true;
    }
    if (auto Max = dyn_cast<arith::MaxUIOp>(Op)) {
      std::string Result = freshValue();
      bind(Max.getResult(), Result);
      OS << Indent << Result << " = tl.maximum(" << name(Max.getLhs()) << ", "
         << name(Max.getRhs()) << ")\n";
      return true;
    }
    if (auto Min = dyn_cast<arith::MinimumFOp>(Op)) {
      std::string Result = freshValue();
      bind(Min.getResult(), Result);
      OS << Indent << Result << " = tl.minimum(" << name(Min.getLhs()) << ", "
         << name(Min.getRhs()) << ")\n";
      return true;
    }
    if (auto Min = dyn_cast<arith::MinSIOp>(Op)) {
      std::string Result = freshValue();
      bind(Min.getResult(), Result);
      OS << Indent << Result << " = tl.minimum(" << name(Min.getLhs()) << ", "
         << name(Min.getRhs()) << ")\n";
      return true;
    }
    if (auto Min = dyn_cast<arith::MinUIOp>(Op)) {
      std::string Result = freshValue();
      bind(Min.getResult(), Result);
      OS << Indent << Result << " = tl.minimum(" << name(Min.getLhs()) << ", "
         << name(Min.getRhs()) << ")\n";
      return true;
    }
    if (auto Neg = dyn_cast<arith::NegFOp>(Op)) {
      std::string Result = freshValue();
      bind(Neg.getResult(), Result);
      OS << Indent << Result << " = -" << name(Neg.getOperand()) << "\n";
      return true;
    }
    if (auto Rem = dyn_cast<arith::RemSIOp>(Op))
      return printBinary(Rem.getResult(), name(Rem.getLhs()), "%",
                         name(Rem.getRhs()), Indent);
    if (auto Rem = dyn_cast<arith::RemUIOp>(Op))
      return printBinary(Rem.getResult(), name(Rem.getLhs()), "%",
                         name(Rem.getRhs()), Indent);
    if (auto XOr = dyn_cast<arith::XOrIOp>(Op))
      return printBinary(XOr.getResult(), name(XOr.getLhs()), "^",
                         name(XOr.getRhs()), Indent);
    if (auto And = dyn_cast<arith::AndIOp>(Op))
      return printBinary(And.getResult(), name(And.getLhs()), "&",
                         name(And.getRhs()), Indent);
    if (auto Or = dyn_cast<arith::OrIOp>(Op))
      return printBinary(Or.getResult(), name(Or.getLhs()), "|",
                         name(Or.getRhs()), Indent);
    if (auto Shift = dyn_cast<arith::ShLIOp>(Op))
      return printBinary(Shift.getResult(), name(Shift.getLhs()), "<<",
                         name(Shift.getRhs()), Indent);
    if (auto Shift = dyn_cast<arith::ShRSIOp>(Op))
      return printBinary(Shift.getResult(), name(Shift.getLhs()), ">>",
                         name(Shift.getRhs()), Indent);
    if (auto Shift = dyn_cast<arith::ShRUIOp>(Op))
      return printBinary(Shift.getResult(), name(Shift.getLhs()), ">>",
                         name(Shift.getRhs()), Indent);
    if (auto Exp = dyn_cast<math::ExpOp>(Op)) {
      std::string Result = freshValue();
      bind(Exp.getResult(), Result);
      OS << Indent << Result << " = ";
      if (Exp->hasAttr("tilelift.fast_math"))
        OS << "libdevice.fast_expf(";
      else
        OS << "tl.exp(";
      OS << name(Exp.getOperand()) << ")\n";
      return true;
    }
    if (auto Sin = dyn_cast<math::SinOp>(Op)) {
      std::string Result = freshValue();
      bind(Sin.getResult(), Result);
      OS << Indent << Result << " = tl.sin(" << name(Sin.getOperand())
         << ")\n";
      return true;
    }
    if (auto Cos = dyn_cast<math::CosOp>(Op)) {
      std::string Result = freshValue();
      bind(Cos.getResult(), Result);
      OS << Indent << Result << " = tl.cos(" << name(Cos.getOperand())
         << ")\n";
      return true;
    }
    if (auto Sqrt = dyn_cast<math::SqrtOp>(Op)) {
      std::string Result = freshValue();
      bind(Sqrt.getResult(), Result);
      OS << Indent << Result << " = tl.sqrt(" << name(Sqrt.getOperand())
         << ")\n";
      return true;
    }
    if (auto Abs = dyn_cast<math::AbsFOp>(Op)) {
      std::string Result = freshValue();
      bind(Abs.getResult(), Result);
      OS << Indent << Result << " = tl.abs(" << name(Abs.getOperand())
         << ")\n";
      return true;
    }
    if (auto Log = dyn_cast<math::LogOp>(Op)) {
      std::string Result = freshValue();
      bind(Log.getResult(), Result);
      OS << Indent << Result << " = tl.log(" << name(Log.getOperand())
         << ")\n";
      return true;
    }
    if (auto Floor = dyn_cast<math::FloorOp>(Op)) {
      std::string Result = freshValue();
      bind(Floor.getResult(), Result);
      OS << Indent << Result << " = tl.floor(" << name(Floor.getOperand())
         << ")\n";
      return true;
    }
    if (auto Pow = dyn_cast<math::PowFOp>(Op)) {
      std::string Result = freshValue();
      bind(Pow.getResult(), Result);
      OS << Indent << Result << " = tl.exp(" << name(Pow.getRhs())
         << " * tl.log(" << name(Pow.getLhs()) << "))\n";
      return true;
    }
    if (auto Tanh = dyn_cast<math::TanhOp>(Op)) {
      std::string Result = freshValue();
      bind(Tanh.getResult(), Result);
      OS << Indent << Result << " = libdevice.tanh("
         << name(Tanh.getOperand()) << ")\n";
      return true;
    }
    if (auto Erf = dyn_cast<math::ErfOp>(Op)) {
      std::string Result = freshValue();
      bind(Erf.getResult(), Result);
      OS << Indent << Result << " = libdevice.erf(" << name(Erf.getOperand())
         << ")\n";
      return true;
    }
    if (auto Rsqrt = dyn_cast<math::RsqrtOp>(Op)) {
      std::string Result = freshValue();
      bind(Rsqrt.getResult(), Result);
      OS << Indent << Result << " = libdevice.rsqrt("
         << name(Rsqrt.getOperand()) << ")\n";
      return true;
    }
    if (auto RoundEven = dyn_cast<math::RoundEvenOp>(Op)) {
      std::string Result = freshValue();
      bind(RoundEven.getResult(), Result);
      OS << Indent << Result << " = libdevice.nearbyint("
         << name(RoundEven.getOperand()) << ")\n";
      return true;
    }
    if (auto Call = dyn_cast<func::CallOp>(Op)) {
      if (Call.getCallee() == "__nv_rsqrtf" && Call.getNumOperands() == 1 &&
          Call.getNumResults() == 1) {
        std::string Result = freshValue();
        bind(Call.getResult(0), Result);
        OS << Indent << Result << " = libdevice.rsqrt("
           << name(Call.getOperand(0)) << ")\n";
        return true;
      }
      if (Call.getCallee() == "__nv_sqrtf" && Call.getNumOperands() == 1 &&
          Call.getNumResults() == 1) {
        std::string Result = freshValue();
        bind(Call.getResult(0), Result);
        OS << Indent << Result << " = tl.sqrt(" << name(Call.getOperand(0))
           << ")\n";
        return true;
      }
      if (Call.getCallee() == "__nv_logf" && Call.getNumOperands() == 1 &&
          Call.getNumResults() == 1) {
        std::string Result = freshValue();
        bind(Call.getResult(0), Result);
        OS << Indent << Result << " = tl.log(" << name(Call.getOperand(0))
           << ")\n";
        return true;
      }
    }
    if (auto Cmp = dyn_cast<arith::CmpIOp>(Op)) {
      std::string Predicate = llvm::StringSwitch<std::string>(
                                  stringifyCmpIPredicate(Cmp.getPredicate()))
                                  .Case("slt", "<")
                                  .Case("sle", "<=")
                                  .Case("sgt", ">")
                                  .Case("sge", ">=")
                                  .Case("ult", "<")
                                  .Case("ule", "<=")
                                  .Case("ugt", ">")
                                  .Case("uge", ">=")
                                  .Case("eq", "==")
                                  .Case("ne", "!=")
                                  .Default("<cmp>");
      return printBinary(Cmp.getResult(), name(Cmp.getLhs()), Predicate,
                         name(Cmp.getRhs()), Indent);
    }
    if (auto Cmp = dyn_cast<arith::CmpFOp>(Op)) {
      std::string Predicate = llvm::StringSwitch<std::string>(
                                  stringifyCmpFPredicate(Cmp.getPredicate()))
                                  .Case("olt", "<")
                                  .Case("ole", "<=")
                                  .Case("ogt", ">")
                                  .Case("oge", ">=")
                                  .Case("ult", "<")
                                  .Case("ule", "<=")
                                  .Case("ugt", ">")
                                  .Case("uge", ">=")
                                  .Case("oeq", "==")
                                  .Case("one", "!=")
                                  .Case("ueq", "==")
                                  .Case("une", "!=")
                                  .Default("<cmp>");
      return printBinary(Cmp.getResult(), name(Cmp.getLhs()), Predicate,
                         name(Cmp.getRhs()), Indent);
    }
    if (auto Select = dyn_cast<arith::SelectOp>(Op)) {
      std::string Result = freshValue();
      bind(Select.getResult(), Result);
      if (Host) {
        OS << Indent << Result << " = " << name(Select.getTrueValue())
           << " if " << name(Select.getCondition()) << " else "
           << name(Select.getFalseValue()) << "\n";
      } else {
        OS << Indent << Result << " = tl.where(" << name(Select.getCondition())
           << ", " << name(Select.getTrueValue()) << ", "
           << name(Select.getFalseValue()) << ")\n";
      }
      return true;
    }
    return false;
  }

  bool printCast(Value ResultValue, Value OperandValue, StringRef Operand,
                 StringRef TritonType, StringRef Indent, bool Host) {
    std::string Result = resultName(ResultValue);
    Type ResultTy = ResultValue.getType();
    bool HostScalarCast = isHostScalar(OperandValue);
    if (Host || HostScalarCast) {
      Type ElementTy = getElementTypeOrSelf(ResultTy);
      if (isa<FloatType>(ElementTy))
        OS << Indent << Result << " = float(" << Operand << ")\n";
      else
        OS << Indent << Result << " = int(" << Operand << ")\n";
      markHostScalar(ResultValue);
    } else if (canElideKernelScalarCast(ResultValue, OperandValue)) {
      OS << Indent << Result << " = " << Operand << "\n";
    } else {
      OS << Indent << Result << " = " << Operand << ".to(" << TritonType
         << ")\n";
    }
    return true;
  }

  bool printBitcast(Value ResultValue, StringRef Operand, StringRef Type,
                    StringRef Indent, bool Host) {
    std::string Result = resultName(ResultValue);
    if (Host)
      OS << Indent << Result << " = " << Operand << "\n";
    else
      OS << Indent << Result << " = " << Operand << ".to(" << Type
         << ", bitcast=True)\n";
    return true;
  }

  bool printBinary(Value ResultValue, StringRef Lhs, StringRef Op,
                   StringRef Rhs, StringRef Indent) {
    std::string Result = resultName(ResultValue);
    OS << Indent << Result << " = " << Lhs << " " << Op << " " << Rhs << "\n";
    return true;
  }

  bool printIndentedOperation(Operation &Op, StringRef Indent) {
    if (printScalarOperation(Op, Indent, /*Host=*/false))
      return true;
    if (auto ProgramId = dyn_cast<tile::GetProgramIdOp>(Op)) {
      printTileGetProgramIdIndented(ProgramId, Indent);
      return true;
    }
    if (auto NumPrograms = dyn_cast<tile::GetNumProgramsOp>(Op)) {
      printTileGetNumProgramsIndented(NumPrograms, Indent);
      return true;
    }
    if (auto MakePtr = dyn_cast<tile::MakePtrOp>(Op)) {
      printTileMakePtr(MakePtr);
      return true;
    }
    if (auto MakeRange = dyn_cast<tile::MakeRangeOp>(Op)) {
      printTileMakeRangeIndented(MakeRange, Indent);
      return true;
    }
    if (auto AddPtr = dyn_cast<tile::AddPtrOp>(Op)) {
      printTileAddPtrIndented(AddPtr, Indent);
      return true;
    }
    if (auto Splat = dyn_cast<tile::SplatOp>(Op)) {
      printTileSplatIndented(Splat, Indent);
      return true;
    }
    if (auto ExpandDims = dyn_cast<tile::ExpandDimsOp>(Op)) {
      printTileExpandDimsIndented(ExpandDims, Indent);
      return true;
    }
    if (auto Broadcast = dyn_cast<tile::BroadcastOp>(Op)) {
      printTileBroadcastIndented(Broadcast, Indent);
      return true;
    }
    if (auto Reshape = dyn_cast<tile::ReshapeOp>(Op)) {
      printTileReshapeIndented(Reshape, Indent);
      return true;
    }
    if (auto Trans = dyn_cast<tile::TransOp>(Op)) {
      printTileTransIndented(Trans, Indent);
      return true;
    }
    if (auto Join = dyn_cast<tile::JoinOp>(Op)) {
      printTileJoinIndented(Join, Indent);
      return true;
    }
    if (auto Split = dyn_cast<tile::SplitOp>(Op)) {
      printTileSplitIndented(Split, Indent);
      return true;
    }
    if (auto Load = dyn_cast<tile::LoadOp>(Op)) {
      printTileLoadIndented(Load, Indent);
      return true;
    }
    if (auto Store = dyn_cast<tile::StoreOp>(Op)) {
      printTileStoreIndented(Store, Indent);
      return true;
    }
    if (auto Atomic = dyn_cast<tile::AtomicRMWOp>(Op)) {
      printTileAtomicRMWIndented(Atomic, Indent);
      return true;
    }
    if (auto Cast = dyn_cast<tile::CastOp>(Op)) {
      printTileCastIndented(Cast, Indent);
      return true;
    }
    if (auto Select = dyn_cast<tile::SelectOp>(Op)) {
      printTileSelectIndented(Select, Indent);
      return true;
    }
    if (auto Dot = dyn_cast<tile::DotOp>(Op)) {
      printTileDotIndented(Dot, Indent);
      return true;
    }
    if (auto Reduce = dyn_cast<tile::ReduceOp>(Op)) {
      printTileReduceIndented(Reduce, Indent);
      return true;
    }
    if (auto For = dyn_cast<affine::AffineForOp>(Op)) {
      printAffineForIndented(For, Indent);
      return true;
    }
    if (auto For = dyn_cast<scf::ForOp>(Op)) {
      printScfForIndented(For, Indent);
      return true;
    }
    if (auto While = dyn_cast<scf::WhileOp>(Op))
      return printScfWhile(While, Indent);
    return false;
  }

  void printBlockBody(func::FuncOp BlockFunc) {
    for (Operation &Op : BlockFunc.getBody().front().without_terminator()) {
      if (printIndentedOperation(Op, "    "))
        continue;
      if (Op.hasTrait<OpTrait::IsTerminator>())
        continue;
      OS << "    # unsupported block op: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
    }
  }

  void printTileGetProgramId(tile::GetProgramIdOp Op) {
    printTileGetProgramIdIndented(Op, "    ");
  }

  void printTileGetProgramIdIndented(tile::GetProgramIdOp Op,
                                     StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.program_id(" << axisNumber(Op.getAxis())
       << ")\n";
  }

  void printTileGetNumPrograms(tile::GetNumProgramsOp Op) {
    printTileGetNumProgramsIndented(Op, "    ");
  }

  void printTileGetNumProgramsIndented(tile::GetNumProgramsOp Op,
                                       StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.num_programs(" << axisNumber(Op.getAxis())
       << ")\n";
  }

  void printTileMakePtr(tile::MakePtrOp Op) {
    if (auto SourceArg = Op->getAttrOfType<IntegerAttr>("tile.source_arg")) {
      bind(Op.getResult(), "arg" + std::to_string(SourceArg.getInt()));
      return;
    }
    if (Op->hasAttr("tile.alloca")) {
      Op.emitError("Triton backend cannot print surviving local tt.make_ptr; "
                   "run local memory promotion or forwarding first");
    } else {
      Op.emitError("cannot print tt.make_ptr without tile.source_arg");
    }
    Failed = true;
    bind(Op.getResult(), valueLiteral(Op.getResult()));
  }

  void printTileMakeRange(tile::MakeRangeOp Op) {
    printTileMakeRangeIndented(Op, "    ");
  }

  void printTileMakeRangeIndented(tile::MakeRangeOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    int64_t Start = Op.getStartAttr().getValue().getSExtValue();
    int64_t End = Op.getEndAttr().getValue().getSExtValue();
    OS << Indent << Result << " = tl.arange(" << Start << ", ";
    if (End < 0)
      OS << "BLOCK";
    else
      OS << End;
    OS << ")\n";
  }

  void printTileAddPtr(tile::AddPtrOp Op) {
    printTileAddPtrIndented(Op, "    ");
  }

  void printTileAddPtrIndented(tile::AddPtrOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = " << name(Op.getPtr()) << " + "
       << name(Op.getOffset()) << "\n";
  }

  void printTileSplat(tile::SplatOp Op) { printTileSplatIndented(Op, "    "); }

  void printTileSplatIndented(tile::SplatOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);

    auto WarpReduced = WarpReduceValues.find(Op.getSrc());
    if (WarpReduced != WarpReduceValues.end()) {
      auto ResultTy = dyn_cast<RankedTensorType>(Op.getType());
      const WarpReduceValueInfo &Info = WarpReduced->second;
      if (ResultTy && ResultTy.getRank() == 1 &&
          ResultTy.getDimSize(0) == Info.Groups * Info.WarpSize) {
        std::string Expanded = freshValue();
        std::string Broadcast = freshValue();
        OS << Indent << Expanded << " = tl.expand_dims(" << name(Op.getSrc())
           << ", 1)\n";
        OS << Indent << Broadcast << " = tl.broadcast_to(" << Expanded << ", ("
           << Info.Groups << ", " << Info.WarpSize << "))\n";
        OS << Indent << Result << " = tl.reshape(" << Broadcast << ", "
           << tritonShape(Op.getType()) << ")\n";
        return;
      }
    }

    if (isa<tile::PointerType>(getElementTypeOrSelf(Op.getType()))) {
      OS << Indent << Result << " = " << name(Op.getSrc()) << " + tl.full("
         << tritonShape(Op.getType()) << ", 0, tl.int32)\n";
      return;
    }
    OS << Indent << Result << " = tl.full(" << tritonShape(Op.getType()) << ", "
       << name(Op.getSrc()) << ", " << tritonType(Op.getType()) << ")\n";
  }

  void printTileExpandDims(tile::ExpandDimsOp Op) {
    printTileExpandDimsIndented(Op, "    ");
  }

  void printTileExpandDimsIndented(tile::ExpandDimsOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.expand_dims(" << name(Op.getSrc()) << ", "
       << Op.getAxis() << ")\n";
  }

  void printTileBroadcast(tile::BroadcastOp Op) {
    printTileBroadcastIndented(Op, "    ");
  }

  void printTileBroadcastIndented(tile::BroadcastOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.broadcast_to(" << name(Op.getSrc()) << ", "
       << tritonShape(Op.getType()) << ")\n";
  }

  void printTileReshape(tile::ReshapeOp Op) {
    printTileReshapeIndented(Op, "    ");
  }

  void printTileReshapeIndented(tile::ReshapeOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.reshape(" << name(Op.getSrc()) << ", "
       << tritonShape(Op.getType()) << ")\n";
  }

  void printTileTrans(tile::TransOp Op) {
    printTileTransIndented(Op, "    ");
  }

  void printTileTransIndented(tile::TransOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.trans(" << name(Op.getSrc());
    for (int32_t Axis : Op.getOrder())
      OS << ", " << Axis;
    OS << ")\n";
  }

  void printTileJoin(tile::JoinOp Op) {
    printTileJoinIndented(Op, "    ");
  }

  void printTileJoinIndented(tile::JoinOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.join(" << name(Op.getLhs()) << ", "
       << name(Op.getRhs()) << ")\n";
  }

  void printTileSplit(tile::SplitOp Op) {
    printTileSplitIndented(Op, "    ");
  }

  void printTileSplitIndented(tile::SplitOp Op, StringRef Indent) {
    std::string Lhs = freshValue();
    std::string Rhs = freshValue();
    bind(Op.getOutLhs(), Lhs);
    bind(Op.getOutRhs(), Rhs);
    OS << Indent << Lhs << ", " << Rhs << " = tl.split(" << name(Op.getSrc())
       << ")\n";
  }

  void printTileLoad(tile::LoadOp Op) { printTileLoadIndented(Op, "    "); }

  std::string printAnyMask(Value Mask, StringRef Indent) {
    std::string Current = name(Mask);
    unsigned Rank = 0;
    if (auto Shaped = dyn_cast<ShapedType>(Mask.getType()))
      Rank = Shaped.getRank();
    for (unsigned I = 0; I < Rank; ++I) {
      std::string Reduced = freshValue();
      OS << Indent << Reduced << " = tl.max(" << Current
         << ".to(tl.int32), axis=0)\n";
      Current = Reduced;
    }
    std::string Result = freshValue();
    OS << Indent << Result << " = " << Current << " != 0\n";
    return Result;
  }

  void printTileLoadIndented(tile::LoadOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    if (auto Splat = Op.getPtr().getDefiningOp<tile::SplatOp>()) {
      if (isa<tile::PointerType>(Splat.getSrc().getType()) &&
          isa<ShapedType>(Op.getResult().getType())) {
        std::string Scalar = freshValue();
        std::string ScalarMask;
        if (Op.getMask())
          ScalarMask = printAnyMask(Op.getMask(), Indent);
        OS << Indent << Scalar << " = tl.load(" << name(Splat.getSrc());
        if (Op.getMask())
          OS << ", mask=" << ScalarMask << ", other=0";
        OS << ")\n";
        std::string Broadcast = freshValue();
        OS << Indent << Broadcast << " = tl.full("
           << tritonShape(Op.getResult().getType()) << ", " << Scalar << ", "
           << tritonType(Op.getResult().getType()) << ")\n";
        if (!Op.getMask()) {
          OS << Indent << Result << " = " << Broadcast << "\n";
          return;
        }
        std::string Other = Op.getOther() ? name(Op.getOther()) : "tl.full(" +
                                 tritonShape(Op.getResult().getType()) +
                                 ", 0, " +
                                 tritonType(Op.getResult().getType()) + ")";
        OS << Indent << Result << " = tl.where(" << name(Op.getMask()) << ", "
           << Broadcast << ", " << Other << ")\n";
        return;
      }
    }
    OS << Indent << Result << " = tl.load(" << name(Op.getPtr());
    if (Op.getMask())
      OS << ", mask=" << name(Op.getMask());
    if (Op.getOther())
      OS << ", other=" << name(Op.getOther());
    OS << ")\n";
  }

  void printTileStore(tile::StoreOp Op) { printTileStoreIndented(Op, "    "); }

  void printTileStoreIndented(tile::StoreOp Op, StringRef Indent) {
    OS << Indent << "tl.store(" << name(Op.getPtr()) << ", "
       << name(Op.getValue());
    if (Op.getMask())
      OS << ", mask=" << name(Op.getMask());
    OS << ")\n";
  }

  void printTileAtomicRMW(tile::AtomicRMWOp Op) {
    printTileAtomicRMWIndented(Op, "    ");
  }

  void printTileAtomicRMWIndented(tile::AtomicRMWOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    StringRef Intrinsic =
        Op.getAtomicRmwOp() == tile::RMWOp::FADD ||
                Op.getAtomicRmwOp() == tile::RMWOp::ADD
            ? "tl.atomic_add"
            : "tl.atomic_add";
    OS << Indent << Result << " = " << Intrinsic << "(" << name(Op.getPtr())
       << ", " << name(Op.getValue());
    if (Op.getMask())
      OS << ", sem=\"relaxed\", mask=" << name(Op.getMask());
    else
      OS << ", sem=\"relaxed\"";
    OS << ")\n";
  }

  void printTileCast(tile::CastOp Op) {
    printTileCastIndented(Op, "    ");
  }

  void printTileCastIndented(tile::CastOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = " << name(Op.getSrc()) << ".to("
       << tritonType(Op.getType()) << ")\n";
  }

  void printTileSelect(tile::SelectOp Op) {
    printTileSelectIndented(Op, "    ");
  }

  void printTileSelectIndented(tile::SelectOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.where(" << name(Op.getCond()) << ", "
       << name(Op.getTrueValue()) << ", " << name(Op.getFalseValue()) << ")\n";
  }

  void printTileDot(tile::DotOp Op) { printTileDotIndented(Op, "    "); }

  void printTileDotIndented(tile::DotOp Op, StringRef Indent) {
    std::string Result = freshValue();
    bind(Op.getResult(), Result);
    OS << Indent << Result << " = tl.dot(" << name(Op.getA()) << ", "
       << name(Op.getB()) << ", " << name(Op.getC()) << ", input_precision=\""
       << tile::stringifyInputPrecision(Op.getInputPrecision()) << "\")\n";
  }

  void printTileReduce(tile::ReduceOp Op) { printTileReduceIndented(Op, "    "); }

  void printTileReduceIndented(tile::ReduceOp Op, StringRef Indent) {
    std::optional<WarpReduceValueInfo> WarpInfo = flatWarpReduceInfo(Op);

    auto Generic = GenericReduceNames.find(Op.getOperation());
    if (Generic != GenericReduceNames.end()) {
      SmallVector<std::string, 4> Srcs;
      for (Value Src : Op.getSrcs()) {
        if (WarpInfo) {
          std::string Reshaped = freshValue();
          OS << Indent << Reshaped << " = tl.reshape(" << name(Src) << ", ("
             << WarpInfo->Groups << ", " << WarpInfo->WarpSize << "))\n";
          Srcs.push_back(Reshaped);
        } else {
          Srcs.push_back(name(Src));
        }
      }

      SmallVector<std::string, 4> Results;
      for (Value Result : Op.getResults()) {
        std::string ResultVar = freshValue();
        bind(Result, ResultVar);
        Results.push_back(ResultVar);
        if (WarpInfo)
          WarpReduceValues[Result] = *WarpInfo;
      }

      OS << Indent << llvm::join(Results, ", ");
      if (Results.size() == 1)
        OS << ",";
      OS << " = tl.reduce((" << llvm::join(Srcs, ", ");
      if (Srcs.size() == 1)
        OS << ",";
      OS << "), axis=" << (WarpInfo ? 1 : Op.getAxis())
         << ", combine_fn=" << Generic->second << ")\n";
      return;
    }

    if (Op.getNumOperands() != 1 || Op.getNumResults() != 1) {
      OS << Indent << "# unsupported reduce arity: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
      Failed = true;
      return;
    }

    StringRef Intrinsic = reduceIntrinsic(Op);
    if (Intrinsic.empty()) {
      OS << Indent << "# unsupported reduce combiner: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
      Failed = true;
      return;
    }

    std::string Result = freshValue();
    bind(Op.getResult().front(), Result);
    if (WarpInfo) {
      std::string Reshaped = freshValue();
      OS << Indent << Reshaped << " = tl.reshape(" << name(Op.getSrcs().front())
         << ", (" << WarpInfo->Groups << ", " << WarpInfo->WarpSize << "))\n";
      WarpReduceValues[Op.getResult().front()] = *WarpInfo;
      OS << Indent << Result << " = tl." << Intrinsic << "(" << Reshaped
         << ", axis=1)\n";
      return;
    }

    OS << Indent << Result << " = tl." << Intrinsic << "("
       << name(Op.getSrcs().front()) << ", axis=" << Op.getAxis() << ")\n";
  }

  StringRef reduceIntrinsic(tile::ReduceOp Op) {
    if (Op.getCombiner().empty())
      return {};
    Block &Block = Op.getCombiner().front();
    auto Return = dyn_cast<tile::ReduceReturnOp>(Block.getTerminator());
    if (!Return || Return.getNumOperands() != 1)
      return {};

    Value Result = Return.getOperand(0);
    if (isa_and_nonnull<arith::AddFOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::AddIOp>(Result.getDefiningOp()))
      return "sum";
    if (isa_and_nonnull<arith::MaximumFOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::MaxSIOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::MaxUIOp>(Result.getDefiningOp()))
      return "max";
    if (isa_and_nonnull<arith::MinimumFOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::MinSIOp>(Result.getDefiningOp()) ||
        isa_and_nonnull<arith::MinUIOp>(Result.getDefiningOp()))
      return "min";
    if (StringRef CallKind = reduceCallKind(Result); !CallKind.empty())
      return CallKind;
    if (isIntegerMaxSelect(Result))
      return "max";
    if (isIntegerMinSelect(Result))
      return "min";
    return {};
  }

  StringRef reduceCallKind(Value Result) {
    auto Call = Result.getDefiningOp<func::CallOp>();
    if (!Call)
      return {};
    StringRef Callee = Call.getCallee();
    if (Callee.contains("fmax"))
      return "max";
    if (Callee.contains("fmin"))
      return "min";
    return {};
  }

  bool isIntegerMaxSelect(Value Result) {
    auto Select = Result.getDefiningOp<arith::SelectOp>();
    if (!Select)
      return false;
    auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp)
      return false;

    Value TrueValue = Select.getTrueValue();
    Value FalseValue = Select.getFalseValue();
    Value Lhs = Cmp.getLhs();
    Value Rhs = Cmp.getRhs();
    switch (Cmp.getPredicate()) {
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::ugt:
    case arith::CmpIPredicate::uge:
      return TrueValue == Lhs && FalseValue == Rhs;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ult:
    case arith::CmpIPredicate::ule:
      return TrueValue == Rhs && FalseValue == Lhs;
    default:
      return false;
    }
  }

  bool isIntegerMinSelect(Value Result) {
    auto Select = Result.getDefiningOp<arith::SelectOp>();
    if (!Select)
      return false;
    auto Cmp = Select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!Cmp)
      return false;

    Value TrueValue = Select.getTrueValue();
    Value FalseValue = Select.getFalseValue();
    Value Lhs = Cmp.getLhs();
    Value Rhs = Cmp.getRhs();
    switch (Cmp.getPredicate()) {
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::ugt:
    case arith::CmpIPredicate::uge:
      return TrueValue == Rhs && FalseValue == Lhs;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ult:
    case arith::CmpIPredicate::ule:
      return TrueValue == Lhs && FalseValue == Rhs;
    default:
      return false;
    }
  }

  void printAffineFor(affine::AffineForOp For) {
    printAffineForIndented(For, "    ");
  }

  void printScfFor(scf::ForOp For) { printScfForIndented(For, "    "); }

  std::string initLoopCarriedScalar(Value Init, BlockArgument Arg,
                                    StringRef Indent) {
    std::string IterName = freshValue();
    OS << Indent << IterName << " = " << name(Init) << "\n";
    bind(Arg, IterName);
    return IterName;
  }

  void printAffineForIndented(affine::AffineForOp For, StringRef Indent) {
    std::string IV = freshValue();
    bind(For.getInductionVar(), IV);

    std::string Lower =
        affineMapResult(For.getLowerBoundMap(), For.getLowerBoundOperands());
    std::string Upper = affineMapUpperBound(For.getUpperBoundMap(),
                                            For.getUpperBoundOperands());

    SmallVector<std::string, 4> IterNames;
    for (BlockArgument Arg : For.getRegionIterArgs()) {
      unsigned Index = Arg.getArgNumber();
      if (Index == 0 || Index - 1 >= For.getInits().size())
        continue;
      IterNames.push_back(
          initLoopCarriedScalar(For.getInits()[Index - 1], Arg, Indent));
    }

    OS << Indent << "for " << IV << " in range(" << Lower << ", " << Upper;
    if (For.getStep() != 1)
      OS << ", " << For.getStep();
    OS << "):\n";
    std::string BodyIndent = (Indent + "    ").str();

    for (Operation &Op : For.getBody()->without_terminator()) {
      if (printIndentedOperation(Op, BodyIndent))
        continue;
      OS << BodyIndent << "# unsupported for op: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
    }

    auto Yield =
        dyn_cast<affine::AffineYieldOp>(For.getBody()->getTerminator());
    if (Yield) {
      for (auto It : llvm::enumerate(Yield.getOperands())) {
        if (It.index() >= IterNames.size())
          break;
        OS << BodyIndent << IterNames[It.index()] << " = " << name(It.value())
           << "\n";
      }
    }

    for (auto It : llvm::enumerate(For.getResults())) {
      if (It.index() >= IterNames.size())
        break;
      bind(It.value(), IterNames[It.index()]);
    }
  }

  void printScfForIndented(scf::ForOp For, StringRef Indent) {
    std::string IV = freshValue();
    bind(For.getInductionVar(), IV);

    SmallVector<std::string, 4> IterNames;
    for (auto It : llvm::enumerate(For.getRegionIterArgs())) {
      IterNames.push_back(
          initLoopCarriedScalar(For.getInitArgs()[It.index()], It.value(),
                                Indent));
    }

    OS << Indent << "for " << IV << " in range("
       << name(For.getLowerBound()) << ", " << name(For.getUpperBound())
       << ", " << name(For.getStep()) << "):\n";
    std::string BodyIndent = (Indent + "    ").str();
    bool PrintedBody = false;

    for (Operation &Op : For.getBody()->without_terminator()) {
      if (printIndentedOperation(Op, BodyIndent)) {
        PrintedBody = true;
        continue;
      }
      OS << BodyIndent << "# unsupported for op: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
      PrintedBody = true;
    }

    auto Yield = dyn_cast<scf::YieldOp>(For.getBody()->getTerminator());
    if (Yield && !IterNames.empty()) {
      OS << BodyIndent << llvm::join(IterNames, ", ") << " = ";
      for (auto It : llvm::enumerate(Yield.getOperands())) {
        if (It.index() != 0)
          OS << ", ";
        OS << name(It.value());
      }
      OS << "\n";
      PrintedBody = true;
    }

    if (!PrintedBody)
      OS << BodyIndent << "pass\n";

    for (auto It : llvm::enumerate(For.getResults())) {
      if (It.index() >= IterNames.size())
        break;
      bind(It.value(), IterNames[It.index()]);
    }
  }

  bool printWhileBodyOperation(Operation &Op, StringRef Indent) {
    return printIndentedOperation(Op, Indent);
  }

  bool printWhileBefore(scf::WhileOp While, StringRef Indent) {
    Block &Before = While.getBefore().front();
    for (Operation &Op : Before.without_terminator()) {
      if (printScalarOperation(Op, Indent, /*Host=*/false))
        continue;
      OS << Indent << "# unsupported while-before op: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
      return false;
    }
    return true;
  }

  bool printScfWhile(scf::WhileOp While, StringRef Indent) {
    if (While.getBefore().empty() || While.getAfter().empty())
      return false;

    Block &Before = While.getBefore().front();
    Block &After = While.getAfter().front();
    auto Condition = dyn_cast<scf::ConditionOp>(Before.getTerminator());
    auto Yield = dyn_cast<scf::YieldOp>(After.getTerminator());
    if (!Condition || !Yield)
      return false;
    if (Before.getNumArguments() != While.getInits().size() ||
        Yield.getNumOperands() != While.getInits().size())
      return false;

    SmallVector<std::string, 8> LoopVars;
    LoopVars.reserve(While.getInits().size());
    for (auto It : llvm::enumerate(While.getInits())) {
      std::string LoopVar =
          initLoopCarriedScalar(It.value(), Before.getArgument(It.index()),
                                Indent);
      LoopVars.push_back(LoopVar);
    }

    if (!printWhileBefore(While, Indent))
      return true;

    std::string ConditionName = name(Condition.getCondition());
    OS << Indent << "while " << ConditionName << ":\n";

    std::string BodyIndent = Indent.str() + "    ";
    for (auto It : llvm::enumerate(After.getArguments())) {
      if (It.index() < Condition.getArgs().size())
        bind(It.value(), name(Condition.getArgs()[It.index()]));
    }

    for (Operation &Op : After.without_terminator()) {
      if (printWhileBodyOperation(Op, BodyIndent))
        continue;
      OS << BodyIndent << "# unsupported while-body op: ";
      Op.print(OS, OpPrintingFlags().skipRegions());
      OS << "\n";
    }

    OS << BodyIndent;
    for (auto It : llvm::enumerate(LoopVars)) {
      if (It.index() != 0)
        OS << ", ";
      OS << It.value();
    }
    OS << " = ";
    for (auto It : llvm::enumerate(Yield.getOperands())) {
      if (It.index() != 0)
        OS << ", ";
      OS << name(It.value());
    }
    OS << "\n";

    for (auto It : llvm::enumerate(Before.getArguments()))
      bind(It.value(), LoopVars[It.index()]);
    printWhileBefore(While, BodyIndent);

    for (auto It : llvm::enumerate(While.getResults())) {
      if (It.index() >= Condition.getArgs().size())
        break;
      bind(It.value(), name(Condition.getArgs()[It.index()]));
    }
    return true;
  }

  std::string tritonShape(Type Ty) {
    auto Shaped = dyn_cast<ShapedType>(Ty);
    if (!Shaped || !Shaped.hasRank())
      return "(BLOCK,)";
    SmallVector<std::string, 4> Dims;
    for (int64_t Dim : Shaped.getShape())
      Dims.push_back(Dim == ShapedType::kDynamic ? "BLOCK"
                                                 : std::to_string(Dim));
    if (Dims.size() == 1)
      return "(" + Dims.front() + ",)";
    return "(" + llvm::join(Dims, ", ") + ")";
  }

  Type getElementTypeOrSelf(Type Ty) {
    if (auto Shaped = dyn_cast<ShapedType>(Ty))
      return Shaped.getElementType();
    return Ty;
  }

  std::string scfParallelTripCount(Value Lower, Value Upper, Value Step) {
    std::optional<int64_t> LowerValue = constantIntValue(Lower);
    std::optional<int64_t> StepValue = constantIntValue(Step);
    if (LowerValue && *LowerValue == 0 && StepValue && *StepValue == 1)
      return name(Upper);

    std::string LowerName = name(Lower);
    std::string UpperName = name(Upper);
    std::string StepName = name(Step);
    return "triton.cdiv(" + UpperName + " - " + LowerName + ", " + StepName +
           ")";
  }

  void printLauncher(func::FuncOp Func, Operation *Launch,
                     func::CallOp LaunchCall, func::FuncOp BlockFunc) {
    resetNames();
    OS << "\n";
    OS << "def " << sanitize(Func.getSymName()) << "(";
    SmallVector<std::string, 8> Args;
    for (auto It : llvm::enumerate(Func.getArguments()))
      Args.push_back("arg" + std::to_string(It.index()));
    OS << llvm::join(Args, ", ") << "):\n";
    for (auto It : llvm::enumerate(Func.getArguments()))
      bind(It.value(), "arg" + std::to_string(It.index()));

    for (Operation &Op : Func.getBody().front().without_terminator()) {
      Operation *LaunchOp =
          Launch ? Launch : LaunchCall.getOperation();
      if (&Op == LaunchOp)
        break;
      if (auto Call = dyn_cast<func::CallOp>(Op)) {
        if (Value MemRef = memsetMemRefOperand(Call))
          OS << "    " << name(MemRef) << ".zero_()\n";
        continue;
      }
      if (printScalarOperation(Op, "    ", /*Host=*/true))
        continue;
    }

    SmallVector<std::string, 3> Grid;
    if (auto AffineLaunch = dyn_cast_or_null<affine::AffineParallelOp>(Launch)) {
      AffineMap UpperMap = AffineLaunch.getUpperBoundsMap();
      std::optional<int64_t> LaneExtent = staticLaneExtent(BlockFunc);
      for (auto It : llvm::enumerate(UpperMap.getResults())) {
        AffineExpr Expr = It.value();
        SmallVector<std::string, 4> Dims;
        SmallVector<std::string, 4> Symbols;
        for (Value Operand : AffineLaunch.getUpperBoundsOperands())
          Symbols.push_back(name(Operand));
        if (It.index() == 0 && LaneExtent) {
          if (std::optional<std::string> Stripped =
                  stripGridLaneFactor(Expr, Dims, Symbols, *LaneExtent)) {
            Grid.push_back(*Stripped);
            continue;
          }
        }
        Grid.push_back(affineExpr(Expr, Dims, Symbols));
      }
    } else if (auto ScfLaunch = dyn_cast_or_null<scf::ParallelOp>(Launch)) {
      for (auto It :
           llvm::seq<unsigned>(0, ScfLaunch.getInductionVars().size())) {
        Grid.push_back(scfParallelTripCount(ScfLaunch.getLowerBound()[It],
                                            ScfLaunch.getUpperBound()[It],
                                            ScfLaunch.getStep()[It]));
      }
    } else {
      Grid.push_back("1");
    }
    if (Grid.size() == 1)
      OS << "    grid = (" << Grid[0] << ",)\n";
    else
      OS << "    grid = (" << llvm::join(Grid, ", ") << ")\n";
    OS << "    " << sanitize(Func.getSymName()) << "_kernel[grid]("
       << llvm::join(Args, ", ") << ", BLOCK=" << blockTileSize(BlockFunc);
    if (!Options.Autotune)
      OS << ", num_warps=" << Options.NumWarps
         << ", num_stages=" << Options.NumStages;
    OS << ")\n";
  }
};

class TritonPrintPass
    : public PassWrapper<TritonPrintPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TritonPrintPass)

  explicit TritonPrintPass(raw_ostream &OS, TritonPrintOptions Options)
      : OS(OS), Options(Options) {}

  StringRef getArgument() const final { return "tile-print-triton"; }

  StringRef getDescription() const final {
    return "Print lifted tile IR as a Triton program.";
  }

  void runOnOperation() final {
    TritonPrinter Printer(getOperation(), OS, Options);
    Printer.print();
    if (Printer.failed())
      signalPassFailure();
  }

private:
  raw_ostream &OS;
  TritonPrintOptions Options;
};

} // namespace

std::unique_ptr<Pass> createTritonPrintPass(raw_ostream &OS,
                                            TritonPrintOptions Options) {
  return std::make_unique<TritonPrintPass>(OS, Options);
}

} // namespace tile_lift
