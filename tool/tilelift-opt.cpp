#include "TileLift/Passes.h"
#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/AsmState.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/FileUtilities.h"
#include "polygeist/Dialect.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;

class MemRefInsider
    : public mlir::MemRefElementTypeInterface::FallbackModel<MemRefInsider> {};

template <typename T>
struct PtrElementModel
    : public mlir::LLVM::PointerElementTypeInterface::ExternalModel<
          PtrElementModel<T>, T> {};

static llvm::cl::opt<std::string>
    InputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                  llvm::cl::init("-"));

static llvm::cl::opt<std::string>
    OutputFilename("o", llvm::cl::desc("Output filename"),
                   llvm::cl::value_desc("filename"), llvm::cl::init("-"));

static llvm::cl::opt<bool>
    AllowUnregisteredDialects("allow-unregistered-dialect",
                              llvm::cl::desc("Allow unknown dialects"),
                              llvm::cl::init(true));

static llvm::cl::opt<bool>
    RunTileLift("tilelift", llvm::cl::desc("Run the TileLift pipeline"),
                llvm::cl::init(false));

static llvm::cl::opt<bool> RunTritonPrint(
    "tile-print-triton",
    llvm::cl::desc("Print Tile IR as a Triton Python program"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> RunTileLangPrint(
    "tile-print-tilelang",
    llvm::cl::desc("Print Tile IR as a TileLang Python program"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> DebugPrintIR(
    "debug-print-ir",
    llvm::cl::desc("Print IR before and after each pass in the pipeline"),
    llvm::cl::init(false));

int main(int Argc, char **Argv) {
  llvm::InitLLVM Init(Argc, Argv);
  tile_lift::registerTileLiftPasses();
  registerPassManagerCLOptions();
  registerAsmPrinterCLOptions();
  PassPipelineCLParser PassPipeline("", "Compiler passes to run", "p");
  llvm::cl::ParseCommandLineOptions(Argc, Argv, "tilelift tool\n");
  if (RunTritonPrint && RunTileLangPrint) {
    llvm::errs() << "--tile-print-triton and --tile-print-tilelang are "
                    "mutually exclusive\n";
    return 1;
  }

  DialectRegistry Registry;
  Registry.insert<affine::AffineDialect, arith::ArithDialect,
                  async::AsyncDialect, cf::ControlFlowDialect,
                  func::FuncDialect, gpu::GPUDialect, LLVM::LLVMDialect,
                  math::MathDialect, memref::MemRefDialect,
                  polygeist::PolygeistDialect, scf::SCFDialect,
                  tensor::TensorDialect, tile_lift::tile::TileDialect,
                  vector::VectorDialect>();

  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMFunctionType::attachInterface<MemRefInsider>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMArrayType::attachInterface<MemRefInsider>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMPointerType::attachInterface<MemRefInsider>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMStructType::attachInterface<MemRefInsider>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, memref::MemRefDialect *Dialect) {
    MemRefType::attachInterface<PtrElementModel<MemRefType>>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMStructType::attachInterface<
        PtrElementModel<LLVM::LLVMStructType>>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMPointerType::attachInterface<
        PtrElementModel<LLVM::LLVMPointerType>>(*Ctx);
  });
  Registry.addExtension(+[](MLIRContext *Ctx, LLVM::LLVMDialect *Dialect) {
    LLVM::LLVMArrayType::attachInterface<PtrElementModel<LLVM::LLVMArrayType>>(
        *Ctx);
  });

  MLIRContext Context(Registry);
  Context.allowUnregisteredDialects(AllowUnregisteredDialects);
  if (DebugPrintIR)
    Context.disableMultithreading();
  Context.loadAllAvailableDialects();

  std::string ErrorMessage;
  auto Input = openInputFile(InputFilename, &ErrorMessage);
  if (!Input) {
    llvm::errs() << ErrorMessage << "\n";
    return 1;
  }

  llvm::SourceMgr SourceMgr;
  SourceMgr.AddNewSourceBuffer(std::move(Input), llvm::SMLoc());
  OwningOpRef<ModuleOp> Module = parseSourceFile<ModuleOp>(SourceMgr, &Context);
  if (!Module) {
    llvm::errs() << "failed to parse input MLIR\n";
    return 1;
  }

  PassManager PM(&Context);
  if (DebugPrintIR) {
    PM.enableIRPrinting(
        /*shouldPrintBeforePass=*/[](Pass *, Operation *) { return true; },
        /*shouldPrintAfterPass=*/[](Pass *, Operation *) { return true; },
        /*printModuleScope=*/true,
        /*printAfterOnlyOnChange=*/true,
        /*printAfterOnlyOnFailure=*/false, llvm::outs());
  }
  if (RunTileLift)
    tile_lift::addTileLiftPipeline(PM);
  if (PassPipeline.hasAnyOccurrences()) {
    auto ErrorHandler = [&](const Twine &Message) {
      emitError(UnknownLoc::get(&Context)) << Message;
      return failure();
    };
    if (failed(PassPipeline.addToPipeline(PM, ErrorHandler)))
      return 1;
  }
  if (failed(applyPassManagerCLOptions(PM)))
    return 1;

  std::unique_ptr<llvm::ToolOutputFile> Output;
  if (RunTritonPrint || RunTileLangPrint) {
    Output = openOutputFile(OutputFilename, &ErrorMessage);
    if (!Output) {
      llvm::errs() << ErrorMessage << "\n";
      return 1;
    }
    if (RunTritonPrint)
      PM.addPass(tile_lift::createTritonPrintPass(Output->os()));
    if (RunTileLangPrint)
      PM.addPass(tile_lift::createTileLangPrintPass(Output->os()));
  }

  if (failed(PM.run(Module.get()))) {
    llvm::errs() << "pass pipeline failed\n";
    return 1;
  }

  if (RunTritonPrint || RunTileLangPrint) {
    Output->keep();
    return 0;
  }

  Output = openOutputFile(OutputFilename, &ErrorMessage);
  if (!Output) {
    llvm::errs() << ErrorMessage << "\n";
    return 1;
  }

  Module->print(Output->os());
  Output->keep();
  return 0;
}
