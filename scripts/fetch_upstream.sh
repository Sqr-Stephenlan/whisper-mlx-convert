#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://github.com/ml-explore/mlx-examples.git"
REVISION="796f5b53cab69a3d48a44233ce21aae889e94a08"
UPSTREAM="$ROOT/upstream/mlx-examples"
ENTRYPOINT="$UPSTREAM/whisper/convert.py"
VERSION_FILE="$UPSTREAM/whisper/mlx_whisper/_version.py"
MLX_WHISPER_VERSION="0.4.3"

cd "$ROOT"

"$ROOT/dev.sh" python -c '
import json, sys
from pathlib import Path
lock = json.loads(Path("config/source-lock.json").read_text(encoding="utf-8"))
expected = (sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
actual = (
    lock["converter"]["url"],
    lock["converter"]["revision"],
    lock["converter"]["local_dir"],
    lock["runtime"]["mlx_whisper_version"],
)
if actual != expected:
    raise SystemExit(f"fetch_upstream.sh constants disagree with source-lock.json: {actual!r}")
' "$URL" "$REVISION" "upstream/mlx-examples" "$MLX_WHISPER_VERSION"

if [[ -e "$UPSTREAM" && ! -d "$UPSTREAM/.git" ]]; then
  echo "Refusing to replace non-Git path: $UPSTREAM" >&2
  exit 1
fi

if [[ ! -d "$UPSTREAM/.git" ]]; then
  mkdir -p "$(dirname "$UPSTREAM")"
  git clone "$URL" "$UPSTREAM"
fi

if [[ -n "$(git -C "$UPSTREAM" status --porcelain)" ]]; then
  echo "Upstream worktree must be clean before checkout" >&2
  git -C "$UPSTREAM" status --short >&2
  exit 1
fi

if ! git -C "$UPSTREAM" cat-file -e "$REVISION^{commit}" 2>/dev/null; then
  git -C "$UPSTREAM" fetch origin "$REVISION"
fi

git -C "$UPSTREAM" checkout --detach "$REVISION"

actual_revision="$(git -C "$UPSTREAM" rev-parse HEAD)"
if [[ "$actual_revision" != "$REVISION" ]]; then
  echo "Converter revision mismatch: expected $REVISION, got $actual_revision" >&2
  exit 1
fi

if [[ ! -f "$ENTRYPOINT" ]]; then
  echo "Missing converter entrypoint: $ENTRYPOINT" >&2
  exit 1
fi

if [[ ! -f "$VERSION_FILE" ]] || ! rg -q "^__version__ = \"$MLX_WHISPER_VERSION\"$" "$VERSION_FILE"; then
  echo "mlx_whisper version is not $MLX_WHISPER_VERSION at pinned revision" >&2
  exit 1
fi

if [[ -n "$(git -C "$UPSTREAM" status --porcelain)" ]]; then
  echo "Upstream worktree is not clean after checkout" >&2
  exit 1
fi

echo "Pinned converter ready: $actual_revision"
echo "Entrypoint: $ENTRYPOINT"
echo "mlx_whisper version: $MLX_WHISPER_VERSION"

