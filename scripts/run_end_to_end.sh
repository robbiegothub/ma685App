#!/usr/bin/env bash
# End-to-end run on synthetic data (macOS/Linux/Git Bash): train -> R report -> tests.
# Usage: scripts/run_end_to_end.sh [--quick] [--dirty]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; [ -x "$PY" ] || PY=".venv/Scripts/python.exe"
RSCRIPT="${RSCRIPT:-Rscript}"

echo "== 1/3 Train"
"$PY" -m ma685 train "$@"
echo "== 2/3 R analysis"
if command -v "$RSCRIPT" >/dev/null 2>&1; then "$RSCRIPT" analysis/run_analysis.R; else echo "Rscript not found; skipping (set RSCRIPT=...)"; fi
echo "== 3/3 Fast tests"
"$PY" -m pytest -m "not slow" -q
echo "Done. Run: runs/$(cat runs/latest.txt)"
