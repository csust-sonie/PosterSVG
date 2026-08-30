#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python >= 3.10 is required, got {sys.version.split()[0]}")
PY
"$PYTHON_BIN" -m compileall eval
"$PYTHON_BIN" -m eval.cli.eval_batch --help >/dev/null
