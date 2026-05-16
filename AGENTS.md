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
