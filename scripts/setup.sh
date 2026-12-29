#!/usr/bin/env bash
# Download the pinned llama.cpp CPU build and the pinned VisionPsy2-850M GGUF files.
#   ./scripts/setup.sh            -> .cache/llama.cpp/ and .cache/models/
# Linux arm64 and x64 are supported (prebuilt llama.cpp release binaries).
# On macOS, install llama.cpp yourself and set LLAMA_SERVER=/path/to/llama-server.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/config.sh"

mkdir -p "$LLAMA_DIR" "$MODEL_DIR"
if [[ ! -x "$LLAMA_DIR/llama-$LLAMA_CPP_TAG/llama-server" ]]; then
  case "$(uname -m)" in
    aarch64|arm64) ARCH=arm64 ;;
    x86_64|amd64)  ARCH=x64 ;;
    *) echo "No prebuilt llama.cpp for $(uname -m); build it from source and set LLAMA_SERVER" >&2; exit 1 ;;
  esac
  URL="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_CPP_TAG/llama-$LLAMA_CPP_TAG-bin-ubuntu-$ARCH.tar.gz"
  echo "Downloading $URL"
  curl -fsSL "$URL" | tar xz -C "$LLAMA_DIR"
fi

for f in "$LM_FILE" "$MMPROJ_FILE"; do
  if [[ ! -f "$MODEL_DIR/$f" ]]; then
    echo "Downloading $GGUF_REPO@$GGUF_REVISION/$f"
    curl -fL --progress-bar -o "$MODEL_DIR/$f.part" \
      "https://huggingface.co/$GGUF_REPO/resolve/$GGUF_REVISION/$f" && mv "$MODEL_DIR/$f.part" "$MODEL_DIR/$f"
  fi
done
(cd "$MODEL_DIR" && sha256sum -c "$ROOT/scripts/models.sha256")
echo "Ready. Next: ./scripts/serve.sh"
