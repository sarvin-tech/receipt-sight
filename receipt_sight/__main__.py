"""receipt-sight command line.

    python -m receipt_sight IMAGE [IMAGE ...] [--out results/] [--model ID_OR_DIR]

Writes <name>.json (final result) and <name>.trace.json (every model call with
its raw text and token probabilities) for each image. Re-running with an
existing trace replays it instead of calling the model again; delete the
trace (or pass --fresh) to run the model from scratch.
"""
import argparse
import json
import sys
from pathlib import Path

from . import pipeline


def main(argv=None):
    ap = argparse.ArgumentParser(prog="receipt_sight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--backend", default="llamacpp", choices=["llamacpp", "transformers"],
                    help="llamacpp: talk to scripts/serve.sh (default, fast on CPU); "
                         "transformers: load the safetensors checkpoint in-process (slow on CPU)")
    ap.add_argument("--server", default=None, help="llama-server URL (default http://127.0.0.1:8080)")
    ap.add_argument("--model", default=None, help="transformers backend: Hub id or local folder")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--max-pixels", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore existing traces")
    ap.add_argument("--max-new-calls", type=int, default=None,
                    help="stop after this many new model calls (resume later)")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shared = {}

    def factory():
        if "m" not in shared and a.backend == "llamacpp":
            from .llamacpp import LlamaServer
            shared["m"] = LlamaServer(a.server)
        if "m" not in shared:
            from .model import DEFAULT_MAX_PIXELS, VisionPsy2
            shared["m"] = VisionPsy2(a.model, dtype=a.dtype, threads=a.threads,
                                     max_pixels=a.max_pixels or DEFAULT_MAX_PIXELS)
        return shared["m"]

    budget = a.max_new_calls
    status = 0
    for img in a.images:
        stem = Path(img).stem
        trace = out / f"{stem}.trace.json"
        if a.fresh and trace.exists():
            trace.unlink()
        try:
            res = pipeline.run(img, trace, factory, budget)
        except TimeoutError as e:
            print(f"{stem}: paused ({e})", file=sys.stderr)
            return 3
        if budget is not None:
            budget = max(0, budget - res["new_model_calls"])
        (out / f"{stem}.json").write_text(json.dumps(res, indent=2) + "\n")
        flagged = ", ".join(res["flagged_fields"]) or "none"
        print(f"{stem}: total={res['result']['total']} flagged={flagged} "
              f"corrections={len(res['corrections'])} model_s={res['model_seconds']}")
    return status


if __name__ == "__main__":
    sys.exit(main())
