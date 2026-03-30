#include <chrono>
#include <iostream>
#include <string>

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "edge/Dialect/Edge/EdgeDialect.h"
#include "edge/Dialect/Edge/EdgePasses.h"
#include "edge/Reference/Interpreter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;

static llvm::cl::opt<std::string>
    inputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                  llvm::cl::Required);

static llvm::cl::opt<std::string>
    functionName("function", llvm::cl::desc("Function to execute"),
                 llvm::cl::init("main"));

static llvm::cl::opt<bool>
    optimize("optimize", llvm::cl::desc("Run the recommended optimization pipeline"),
             llvm::cl::init(false));

static llvm::cl::opt<int>
    repeatCount("repeat", llvm::cl::desc("Repeat execution count"),
                llvm::cl::init(1));

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  llvm::cl::ParseCommandLineOptions(argc, argv, "edge dialect reference runner\n");

  DialectRegistry registry;
  registry.insert<edge::EdgeDialect, arith::ArithDialect, func::FuncDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  llvm::SourceMgr sourceMgr;
  auto file = llvm::MemoryBuffer::getFileOrSTDIN(inputFilename);
  if (std::error_code ec = file.getError()) {
    llvm::errs() << "failed to open input: " << ec.message() << "\n";
    return 1;
  }

  sourceMgr.AddNewSourceBuffer(std::move(*file), SMLoc());
  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(sourceMgr, &context);
  if (!module) {
    llvm::errs() << "failed to parse module\n";
    return 1;
  }

  if (optimize) {
    edge::registerEdgePasses();
    PassManager pm(&context);
    pm.addPass(edge::createEdgeShapeInferencePass());
    pm.addPass(edge::createEdgePrepareInt8Pass());
    pm.addPass(edge::createEdgeCanonicalizePass());
    pm.addPass(createCSEPass());
    pm.addPass(edge::createEdgeFuseLinearReluPass());
    pm.addPass(edge::createEdgeCleanupPass());
    if (failed(pm.run(*module))) {
      llvm::errs() << "optimization pipeline failed\n";
      return 1;
    }
  }

  edge::Interpreter interpreter;
  std::optional<edge::RunResult> result;

  auto start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repeatCount; ++i) {
    result = interpreter.run(*module, functionName);
    if (!result) {
      llvm::errs() << "reference execution failed\n";
      return 1;
    }
  }
  auto end = std::chrono::high_resolution_clock::now();

  auto millis = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
  llvm::outs() << result->pretty << "\n";
  llvm::outs() << "elapsed_ms=" << millis << " repeat=" << repeatCount << "\n";
  return 0;
}
