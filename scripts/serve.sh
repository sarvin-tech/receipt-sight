#!/usr/bin/env bash
# Start VisionPsy2-850M in llama-server (CPU, non-thinking mode) on 127.0.0.1:$PORT.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/config.sh"
[[ -x "$LLAMA_SERVER" ]] || { echo "llama-server not found; run ./scripts/setup.sh" >&2; exit 1; }
export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$LLAMA_SERVER" \
  -m "$MODEL_DIR/$LM_FILE" --mmproj "$MODEL_DIR/$MMPROJ_FILE" \
  -c 8192 -ngl 0 -t "$THREADS" \
  --image-min-tokens "$IMAGE_MIN_TOKENS" --image-max-tokens "$IMAGE_MAX_TOKENS" \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --host 127.0.0.1 --port "$PORT"
