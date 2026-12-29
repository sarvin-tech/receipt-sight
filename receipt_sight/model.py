"""Thin wrapper around VisionPsy2 (Hugging Face Transformers).

Follows the official usage on the model card: image first, then the
question, enable_thinking=False, greedy decoding. On top of that it keeps the
probability the model gave to every token it produced, which the pipeline
uses as a per-field confidence signal.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

MODEL_ID = "qvac/VisionPsy2-850M"
# Pinned Hugging Face commit of qvac/VisionPsy2-850M (2026-12-10).
MODEL_REVISION = "f394118eec4441c9a3f3e282402778f550ca8241"
# The processor default allows up to 16M pixels per image. On a CPU that is
# far too many visual tokens, so images are capped at about 0.6 megapixels
# (~576 visual tokens), which keeps printed text legible.
DEFAULT_MAX_PIXELS = 768 * 768


@dataclass
class Generation:
    text: str
    # One (decoded piece, probability) pair per generated token.
    tokens: list[tuple[str, float]] = field(default_factory=list)
    seconds: float = 0.0
    prompt_tokens: int = 0


class VisionPsy2:
    def __init__(self, model: str | None = None, revision: str | None = None,
                 dtype: str = "float32", max_pixels: int = DEFAULT_MAX_PIXELS,
                 threads: int | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        self.model_id = model or os.environ.get("RECEIPT_SIGHT_MODEL", MODEL_ID)
        local = os.path.isdir(self.model_id)
        self.revision = None if local else (revision or MODEL_REVISION)
        # A local copy can carry the Hub commit it came from in a REVISION file.
        rev_file = os.path.join(self.model_id, "REVISION")
        self.source_revision = (open(rev_file).read().strip() if local and os.path.exists(rev_file)
                                else self.revision)
        self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        ip = self.processor.image_processor
        ip.size = {"longest_edge": max_pixels, "shortest_edge": min(65536, max_pixels)}
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=self.revision, dtype=getattr(torch, dtype),
        ).eval()
        self.dtype = dtype
        self.max_pixels = max_pixels

    def ask(self, image_path: str, prompt: str, max_new_tokens: int = 400) -> Generation:
        torch = self.torch
        messages = [{"role": "user", "content": [
            {"type": "image", "url": os.path.abspath(image_path)},
            {"type": "text", "text": prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        ).to(self.model.device)
        n_in = inputs["input_ids"].shape[1]
        from transformers import LogitsProcessor, LogitsProcessorList

        step_probs: list[float] = []

        class RecordTopProb(LogitsProcessor):
            # Greedy decoding picks the arg-max token, so its probability is
            # the max of the softmax. Recording it here avoids keeping the full
            # vocabulary scores for every step in memory.
            def __call__(self, input_ids, scores):
                step_probs.append(float(torch.softmax(scores[0].float(), dim=-1).max()))
                return scores

        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                logits_processor=LogitsProcessorList([RecordTopProb()]),
            )
        seconds = time.time() - t0
        ids = out[0, n_in:].tolist()
        tok = self.processor.tokenizer
        special = set(tok.all_special_ids)
        tokens = []
        for step, tid in enumerate(ids):
            if tid in special:
                continue
            tokens.append((tok.decode([tid]), round(step_probs[step], 4)))
        text = "".join(t for t, _ in tokens)
        return Generation(text=text.strip(), tokens=tokens, seconds=seconds, prompt_tokens=n_in)
