cmake_minimum_required(VERSION 3.20)

project(TileLift LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)
find_path(Z3_INCLUDE_DIR z3++.h REQUIRED)
find_library(Z3_LIBRARY z3 REQUIRED)

message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(POLYGEIST_ROOT_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/.cache/polygeist"
  CACHE PATH "Root directory containing the Polygeist source tree and LLVM build")
set(POLYGEIST_SOURCE_DIR
  "${POLYGEIST_ROOT_DIR}/Polygeist"
  CACHE PATH "Polygeist source directory")
set(POLYGEIST_BUILD_DIR
  "${POLYGEIST_ROOT_DIR}/llvm-build-main"
  CACHE PATH "Polygeist LLVM build directory")
set(POLYGEIST_DIALECT_LIB
  "${POLYGEIST_BUILD_DIR}/lib/libMLIRPolygeist.a")
set(POLYGEIST_TRANSFORMS_LIB
  "${POLYGEIST_BUILD_DIR}/lib/libMLIRPolygeistTransforms.a")

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${Z3_INCLUDE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
include_directories(${POLYGEIST_SOURCE_DIR}/include)
include_directories(${POLYGEIST_BUILD_DIR}/tools/polygeist/include)
add_definitions(${LLVM_DEFINITIONS})

add_library(tilelift_config INTERFACE)
target_include_directories(tilelift_config INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  ${POLYGEIST_SOURCE_DIR}/include
  ${POLYGEIST_BUILD_DIR}/tools/polygeist/include
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
)

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/include/TileLift")
set(LLVM_TARGET_DEFINITIONS include/TileLift/TileOps.td)
mlir_tablegen(include/TileLift/TileOpsDialect.h.inc -gen-dialect-decls
              -dialect=tt)
mlir_tablegen(include/TileLift/TileOpsDialect.cpp.inc -gen-dialect-defs
              -dialect=tt)
mlir_tablegen(include/TileLift/TileOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(include/TileLift/TileOpsEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(include/TileLift/TileOpsTypes.h.inc -gen-typedef-decls)
mlir_tablegen(include/TileLift/TileOpsTypes.cpp.inc -gen-typedef-defs)
mlir_tablegen(include/TileLift/TileOps.h.inc -gen-op-decls)
mlir_tablegen(include/TileLift/TileOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(TileLiftOpsIncGen)

add_mlir_library(TileLiftIR
  lib/TileIR.cpp
  lib/AccessAnalysis.cpp
  lib/AffineBoundAnalysis.cpp
  lib/TileLangEmitAnalysis.cpp
  lib/TileLangPrintUtils.cpp
  lib/TileExtractBlockPass.cpp
  lib/LiftReductionsPass.cpp
  lib/NormalizeScfWhilePass.cpp
  lib/SimplifyIndexArithPass.cpp
  lib/LowerToTileIRPass.cpp
  lib/Mem2RegPass.cpp
  lib/ConvToDotPass.cpp
  lib/RecognizeCubReductionsPass.cpp
  lib/RecognizeDotPass.cpp
  lib/RecognizeLoopReductionsPass.cpp
  lib/SLPVectorizePass.cpp
  lib/AssignLayoutPass.cpp
  lib/ScheduleReductionsPass.cpp
  lib/TileLangPrintPass.cpp
  lib/TileLangPrintPassEntry.cpp
  lib/TritonPrintPass.cpp
  lib/Passes.cpp

  DEPENDS
  TileLiftOpsIncGen

  LINK_LIBS PUBLIC
  MLIRAffineAnalysis
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRMathDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSupport
)
target_link_libraries(TileLiftIR PUBLIC tilelift_config ${Z3_LIBRARY})

add_llvm_executable(tilelift-opt
  tool/tilelift-opt.cpp
)
llvm_update_compile_flags(tilelift-opt)
target_link_libraries(tilelift-opt PRIVATE
  TileLiftIR
  MLIRAffineDialect
  MLIRArithDialect
  MLIRAsyncDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
  ${POLYGEIST_DIALECT_LIB}
  ${POLYGEIST_TRANSFORMS_LIB}
  MLIROpenMPDialect
  MLIRTransforms
  MLIRVectorDialect
)

add_custom_target(tilelift
  DEPENDS tilelift-opt
  COMMENT "TileLift skeleton target"
)

find_program(TILELIFT_FILECHECK FileCheck
  HINTS "${LLVM_TOOLS_BINARY_DIR}" "${POLYGEIST_BUILD_DIR}/bin")

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/tests/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/lit.cfg.py
)

add_lit_testsuite(check-tilelift "Running TileLift regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}/tests
  DEPENDS tilelift-opt
)
