"""VisionPsy2 through llama.cpp's OpenAI-compatible llama-server.

This is the default backend: the official GGUF build runs at interactive
speed on a plain CPU. Start the server with scripts/serve.sh first.
Each request asks for the log-probability of every generated token, which the
pipeline turns into a per-field confidence.
"""
from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import time
import urllib.request

from .model import Generation

GGUF_REPO = "qvac/VisionPsy2-850M-GGUF"
# Pinned Hugging Face commit of qvac/VisionPsy2-850M-GGUF.
GGUF_REVISION = "b5bc085688ccfa7000829ebfdc23dee970940b05"
LM_FILE = "VisionPsy2-850M-q8_0.gguf"
MMPROJ_FILE = "mmproj-VisionPsy2-850M-q8.gguf"
LLAMA_CPP_TAG = "b11938"  # the release the official VisionPsy2 scripts were tested with


class LlamaServer:
    def __init__(self, base_url: str | None = None, timeout: float = 600):
        self.base_url = (base_url or os.environ.get("RECEIPT_SIGHT_SERVER",
                                                    "http://127.0.0.1:8080")).rstrip("/")
        self.timeout = timeout
        # Local server: never route through an HTTP proxy from the environment.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.model_id = f"{GGUF_REPO}/{LM_FILE} + {MMPROJ_FILE}"
        self.source_revision = GGUF_REVISION
        self.revision = GGUF_REVISION
        self.dtype = "q8_0 (llama.cpp)"
        self.max_pixels = os.environ.get("IMAGE_MAX_TOKENS", "1024") + " visual tokens max"

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout) as r:
            return json.load(r)

    def ask(self, image_path: str, prompt: str, max_new_tokens: int = 400) -> Generation:
        mime = mimetypes.guess_type(image_path)[0] or "image/png"
        with open(image_path, "rb") as fh:
            data = base64.b64encode(fh.read()).decode()
        body = {
            "messages": [{"role": "user", "content": [
                # Image first, then the question (as the model card asks).
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                {"type": "text", "text": prompt},
            ]}],
            "temperature": 0,  # greedy, like the reported benchmark numbers
            "max_tokens": max_new_tokens,
            "logprobs": True,
            "top_logprobs": 1,
            "cache_prompt": False,
        }
        t0 = time.time()
        r = self._post("/v1/chat/completions", body)
        seconds = time.time() - t0
        choice = r["choices"][0]
        tokens = [(t["token"], round(math.exp(t["logprob"]), 4))
                  for t in (choice.get("logprobs") or {}).get("content") or []]
        text = choice["message"]["content"] or ""
        return Generation(text=text.strip(), tokens=tokens, seconds=seconds,
                          prompt_tokens=r.get("usage", {}).get("prompt_tokens", 0))
