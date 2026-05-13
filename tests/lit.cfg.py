import os

import lit.formats
from lit.llvm import llvm_config

config.name = "TileLift"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.tilelift_obj_root

llvm_config.with_environment("PATH", config.tilelift_tools_dir, append_path=True)
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

config.substitutions.append(
    ("%tilelift-opt", os.path.join(config.tilelift_tools_dir, "tilelift-opt"))
)
config.substitutions.append(("%FileCheck", config.filecheck))
