#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV="${UV:-/opt/homebrew/bin/uv}"
VENV="$ROOT/.venv"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/build/uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/build/python}"
export HF_HOME="${HF_HOME:-$ROOT/build/huggingface}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"

ensure_uv() {
  if [[ ! -x "$UV" ]]; then
    echo "uv is required at $UV (override with UV=/path/to/uv)" >&2
    exit 1
  fi
}

ensure_venv() {
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "Missing .venv; run ./dev.sh bootstrap first" >&2
    exit 1
  fi
}

run_python() {
  ensure_venv
  "$VENV/bin/python" "$@"
}

future_stage() {
  echo "$1 is implemented in a later stage of MLX_MODEL_CONVERSION_EXECUTION_PLAN.md" >&2
  exit 2
}

cd "$ROOT"
command="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$command" in
  bootstrap)
    ensure_uv
    if [[ ! -x "$VENV/bin/python" ]]; then
      "$UV" venv --python 3.11 "$VENV"
    fi
    "$UV" sync --python "$VENV/bin/python"
    ;;
  doctor)
    run_python scripts/doctor.py
    ;;
  lock)
    ensure_uv
    "$UV" lock --python 3.11
    ;;
  fetch-upstream)
    scripts/fetch_upstream.sh
    ;;
  download)
    run_python scripts/download_source.py
    ;;
  convert)
    run_python scripts/convert_fp16.py
    ;;
  manifest)
    run_python scripts/build_manifest.py
    ;;
  verify)
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_python scripts/verify_structure.py
    ;;
  smoke)
    if [[ $# -ne 1 ]]; then
      echo "Usage: ./dev.sh smoke <audio-path>" >&2
      exit 2
    fi
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_python scripts/smoke_transcribe.py "$1"
    ;;
  compare)
    if [[ $# -ne 2 ]]; then
      echo "Usage: ./dev.sh compare <audio-path> <ct2-srt>" >&2
      exit 2
    fi
    run_python scripts/compare_with_ct2.py "$1" "$2"
    ;;
  build-runtime)
    run_python scripts/build_runtime_wheel.py
    ;;
  test-runtime)
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_python scripts/test_runtime_wheel.py
    ;;
  export)
    if [[ $# -ne 1 ]]; then
      echo "Usage: ./dev.sh export <AI-translate-root>" >&2
      exit 2
    fi
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_python scripts/export_to_main.py "$1"
    ;;
  all)
    future_stage all
    ;;
  python)
    ensure_venv
    exec "$VENV/bin/python" "$@"
    ;;
  pip)
    ensure_uv
    ensure_venv
    exec "$UV" pip --python "$VENV/bin/python" "$@"
    ;;
  pytest|ruff|mypy)
    ensure_venv
    exec "$VENV/bin/python" -m "$command" "$@"
    ;;
  help|-h|--help)
    sed -n '/^case /,/^esac$/p' "$0" | sed -n 's/^  \([^)|]*\).*/\1/p'
    ;;
  *)
    echo "Unknown command: $command" >&2
    exit 2
    ;;
esac
