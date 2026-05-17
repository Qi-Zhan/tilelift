# Project Instructions

The user wants complete control over this rewrite.

- Keep every change small and explicitly scoped.
- Do only what the user asked for in the latest request.
- Report what was changed promptly and concretely.
- Ask questions when intent, scope, or design choices are unclear.
- Do not automatically implement extra features, abstractions, refactors, tests,
  tooling, or cleanup unless the user explicitly asks for them.
- Do not touch unrelated files or existing user changes.
- For build-related code changes, run the build and fix compile errors before
  reporting completion.
- Always use `uv` for Python scripts and Python-based tooling in this project.
- Before modifying a pass, first inspect the surrounding pipeline semantics and
  identify the correct responsibility boundary. Do not patch a local symptom
  into the nearest pass if the change belongs in lowering, memory promotion,
  reduction recognition, backend legalization, or testing.
- When IR change tracing is specifically needed, use MLIR's pass-manager
  options such as `--mlir-print-ir-before-all`,
  `--mlir-print-ir-after-all`, `--mlir-print-ir-after-change`, and
  `--mlir-print-ir-module-scope`. Do not enable full IR printing for routine
  commands because it produces very large output.
- Whenever a case is newly fixed, newly passes, or has updated correctness or
  speed results, check whether `bench/hecbench-new/README.md` needs its status
  or benchmark data updated in the same scoped change.
