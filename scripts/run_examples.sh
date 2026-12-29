#!/usr/bin/env bash
# Run every example through the pipeline, then score it with the separate checker.
#   ./scripts/run_examples.sh          (starts and stops llama-server itself)
#   IMAGES="my/*.jpg" OUT=out ./scripts/run_examples.sh   (other images / output folder)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/config.sh
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
mkdir -p .cache
./scripts/serve.sh > .cache/server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -sf --noproxy '*' "http://127.0.0.1:$PORT/health" >/dev/null && break
  sleep 1
done
OUT="${OUT:-results}"
# shellcheck disable=SC2086
python -m receipt_sight ${IMAGES:-examples/*.png} --out "$OUT" --fresh --server "http://127.0.0.1:$PORT"
python checker/check.py --results "$OUT" --expected examples --write "$OUT/scores.json"
