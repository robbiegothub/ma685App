#!/usr/bin/env bash
# One-command demo: API on :8000 (trained model if a run exists, else mock) + Streamlit front end on :8501.
# Waits until both are healthy, opens the browser, and stops both on Ctrl+C.
# Usage:  scripts/demo.sh [--mock] [--no-browser]       (env: API_PORT, UI_PORT, TIMEOUT_SEC)
# Synthetic data only. Research prototype, not for clinical use.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/.venv/Scripts/python.exe" ]]; then PY="$ROOT/.venv/Scripts/python.exe"
else echo "venv python not found under $ROOT/.venv" >&2; exit 1; fi

API_PORT="${API_PORT:-8000}"; UI_PORT="${UI_PORT:-8501}"; TIMEOUT_SEC="${TIMEOUT_SEC:-90}"
MOCK=0; BROWSER=1
for a in "$@"; do
  case "$a" in
    --mock) MOCK=1 ;;
    --no-browser) BROWSER=0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

healthy() { curl -fsS -o /dev/null --max-time 2 "$1" 2>/dev/null; }
for p in "$API_PORT" "$UI_PORT"; do
  if healthy "http://127.0.0.1:$p/" || healthy "http://127.0.0.1:$p/health"; then
    echo "Port $p is already in use; stop that server or set API_PORT/UI_PORT." >&2; exit 1
  fi
done

RUN_ID=""
[[ -f runs/latest.txt ]] && RUN_ID="$(head -n1 runs/latest.txt | tr -d '[:space:]')"
if [[ $MOCK -eq 0 && -n "$RUN_ID" && -d "runs/$RUN_ID" ]]; then
  unset MA685_MOCK; MODE="trained model ($RUN_ID)"
else
  export MA685_MOCK=1; MODE="mock"
fi
export MA685_API_URL="http://127.0.0.1:$API_PORT"
LOG_DIR="${TMPDIR:-/tmp}/ma685-demo"; mkdir -p "$LOG_DIR"

API_PID=""; UI_PID=""
cleanup() {
  echo "== Stopping servers"
  [[ -n "$UI_PID" ]] && kill "$UI_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "== Starting API on :$API_PORT ($MODE). Log: $LOG_DIR/api.log"
"$PY" -m ma685 serve --host 127.0.0.1 --port "$API_PORT" >"$LOG_DIR/api.log" 2>&1 &
API_PID=$!
echo "== Starting Streamlit on :$UI_PORT. Log: $LOG_DIR/ui.log"
"$PY" -m streamlit run frontend/app.py --server.port "$UI_PORT" --server.address 127.0.0.1 \
  --server.headless true --browser.gatherUsageStats false --theme.base light >"$LOG_DIR/ui.log" 2>&1 &
UI_PID=$!

deadline=$(( $(date +%s) + TIMEOUT_SEC )); api_ok=0; ui_ok=0
while (( $(date +%s) < deadline )) && (( api_ok == 0 || ui_ok == 0 )); do
  kill -0 "$API_PID" 2>/dev/null || { echo "API exited early; see $LOG_DIR/api.log" >&2; exit 1; }
  kill -0 "$UI_PID" 2>/dev/null || { echo "Streamlit exited early; see $LOG_DIR/ui.log" >&2; exit 1; }
  (( api_ok )) || { healthy "http://127.0.0.1:$API_PORT/health" && api_ok=1; } || true
  (( ui_ok )) || { healthy "http://127.0.0.1:$UI_PORT/_stcore/health" && ui_ok=1; } || true
  (( api_ok && ui_ok )) || sleep 0.5
done
if (( api_ok == 0 || ui_ok == 0 )); then
  echo "Timed out after ${TIMEOUT_SEC}s (api=$api_ok ui=$ui_ok). Logs in $LOG_DIR" >&2; exit 1
fi

URL="http://localhost:$UI_PORT"
echo "== Ready: API http://127.0.0.1:$API_PORT (docs: /docs) | App $URL"
echo "== Press Ctrl+C to stop both."
if (( BROWSER )); then
  if command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1 || true
  elif command -v open >/dev/null; then open "$URL" || true
  elif command -v cmd.exe >/dev/null; then cmd.exe /c start "" "$URL" || true; fi
fi
while kill -0 "$API_PID" 2>/dev/null && kill -0 "$UI_PID" 2>/dev/null; do sleep 1; done
echo "A server stopped on its own; shutting down the other. Logs: $LOG_DIR" >&2
