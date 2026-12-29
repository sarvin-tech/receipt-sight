# Shared, pinned settings for the scripts. Override any of them from the environment.
LLAMA_CPP_TAG="${LLAMA_CPP_TAG:-b11938}"   # release used by the official VisionPsy2 llama.cpp scripts
GGUF_REPO="${GGUF_REPO:-qvac/VisionPsy2-850M-GGUF}"
GGUF_REVISION="${GGUF_REVISION:-b5bc085688ccfa7000829ebfdc23dee970940b05}"
LM_FILE="${LM_FILE:-VisionPsy2-850M-q8_0.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-VisionPsy2-850M-q8.gguf}"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/.cache/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$ROOT/.cache/models}"
LLAMA_SERVER="${LLAMA_SERVER:-$LLAMA_DIR/llama-$LLAMA_CPP_TAG/llama-server}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 4)}"
# Visual-token budget per image. The official eval allows up to 16384; 1024 keeps a
# CPU run fast and still reads A4 invoices at 150 dpi.
IMAGE_MIN_TOKENS="${IMAGE_MIN_TOKENS:-64}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-1024}"
