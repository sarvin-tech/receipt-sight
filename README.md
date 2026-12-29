# receipt-sight

Turn a photo of an invoice or receipt into structured JSON (seller, number, date,
currency, line items, subtotal, VAT, total) with **VisionPsy2-850M**, running locally
on a CPU, and **flag the fields it can't actually read instead of guessing them**.

Built for the VisionPsy Hackathon (Everyday apps track). Who it helps: small
businesses, freelancers and bookkeepers who type receipts into accounting or
e-invoicing tools by hand. A wrong total that looks right costs more than an empty
field, so the goal is zero silent errors, not a full form at any price.

## What it does

```
photo ──► VisionPsy2: read into JSON ──► VisionPsy2: transcribe the page
               │                                   │
               └──► per-field confidence           └──► is each value printed on the page?
                    (token probabilities)                 + arithmetic checks
                                     │
                     flagged field ──► VisionPsy2: one short question about that field
                                     │              ("... or answer NOT VISIBLE")
                                     ▼
          accept only values that are printed on the page or implied by printed
          values; otherwise null + 🚩 flag with the model's candidates; every
          change from the first answer is recorded as a correction ✏️
```

1. **Read.** VisionPsy2 fills a fixed JSON schema. Each value gets a confidence:
   the lowest probability of any token the model produced for it.
2. **Ground.** VisionPsy2 transcribes the page line by line. A value that is not in
   its own transcription (a `0.00` VAT or a `USD` that appears nowhere on the page)
   is treated as a guess.
3. **Check.** Quantity × unit price = amount, lines add up to the subtotal or total
   (VAT-exclusive invoices and VAT-inclusive receipts both pass), subtotal + VAT =
   total, VAT matches the rate. Arithmetic only counts as support when it uses
   printed values.
4. **Ask again.** For every key field that is missing, low-confidence, not on the
   page or inconsistent (and always for the total), VisionPsy2 gets one targeted
   question with an explicit `NOT VISIBLE` way out.
5. **Decide.** Accept, correct, or set to `null` and flag. The output keeps the
   original answer, the transcription, every follow-up question and answer, the
   flags and the corrections, so a person can see what the model saw and what
   changed.

## Results (4 synthetic examples, see [RESULTS.md](RESULTS.md))

| | VisionPsy2's first answer | receipt-sight final |
|---|---|---|
| key fields correct | 27 / 32 | 27 / 32 |
| **wrong and not flagged** | **4 / 32** | **0 / 32** |
| flagged or null where unreadable | 0 / 32 | 5 / 32 |
| line items fully correct | 10 / 14 | 14 / 14 |

The four silent errors were all on the blurry photo whose totals are cut off: the
model invented `total 614.50`, `VAT 0`, `VAT 0.00` and `USD`. The final result sets
them to `null` and flags them. On the cafe receipt the currency (`TRY`, printed next
to TOTAL) and two unit prices are corrected. These are 4 documents, so treat the
numbers as a smoke test, not a benchmark.

## Setup and run

Tested on Linux aarch64 (2 vCPU Arm Neoverse-V2, 8 GB RAM, no GPU) with Python 3.12.
`setup.sh` downloads prebuilt llama.cpp for Linux arm64 or x64; on macOS, install
llama.cpp yourself and set `LLAMA_SERVER=/path/to/llama-server`.

```bash
git clone https://github.com/sarvin-tech/receipt-sight.git
cd receipt-sight
python3 -m venv .venv && . .venv/bin/activate
pip install pytest Pillow          # the pipeline itself needs only the standard library

./scripts/setup.sh                 # llama.cpp b11938 + VisionPsy2-850M GGUF (~0.9 GB), checks sha256
./scripts/run_examples.sh          # starts llama-server, runs all examples, scores them
python scripts/make_results_md.py  # rebuilds RESULTS.md
python -m pytest -q                # unit tests + replay of the recorded model answers
```

Your own photo (with `./scripts/serve.sh` running in another terminal):

```bash
python -m receipt_sight my_receipt.jpg --out out/
cat out/my_receipt.json            # result, flagged_fields, flags, corrections, raw answers
```

Score results without the model (only reads JSON):

```bash
python checker/check.py --results results --expected examples --write results/scores.json
```

`results/*.trace.json` hold every prompt, raw VisionPsy2 answer and token
probability from the recorded run. Re-running without `--fresh` replays them, so
the pipeline logic and the scores can be checked on any machine without the model;
`tests/test_pipeline.py` does exactly that.

## Model and settings

| | |
|---|---|
| Model | VisionPsy2-850M, official GGUF build [`qvac/VisionPsy2-850M-GGUF`](https://huggingface.co/qvac/VisionPsy2-850M-GGUF) |
| Files | `VisionPsy2-850M-q8_0.gguf` + `mmproj-VisionPsy2-850M-q8.gguf` (sha256 in `scripts/models.sha256`) |
| Pinned revision | Hub commit `b5bc085688ccfa7000829ebfdc23dee970940b05` |
| Runtime | llama.cpp release `b11938` (the release the official VisionPsy2 llama.cpp scripts use), `llama-server`, CPU only |
| Decoding | greedy (`temperature 0`), non-thinking mode (`enable_thinking: false`), image before text |
| Image budget | 64 to 1024 visual tokens per image (the official eval allows up to 16384; 1024 keeps CPU runs fast) |
| Speed on the test device | about 30 to 90 s of model time per document for 3 to 7 model calls |

Prompts are in `receipt_sight/pipeline.py` (`EXTRACT_PROMPT`, `TRANSCRIBE_PROMPT`,
`QUESTIONS`). The confidence threshold (0.5) was fixed before looking at results.

**Transformers backend (optional, slower).** `--backend transformers` loads the
safetensors checkpoint `qvac/VisionPsy2-850M` at commit
`f394118eec4441c9a3f3e282402778f550ca8241`, following the model card's usage code
(`pip install -e ".[transformers]"`). On the 2-CPU test machine it needed about
50 s per JSON answer in float32 and bfloat16 was much slower, so every reported
result comes from the llama.cpp backend. It was only smoke-tested on the first
pass of two examples.

## Layout

```
receipt_sight/   extraction code: model backends, parsing, grounding, checks, pipeline, CLI
checker/         check.py: scores results against ground truth; imports nothing from receipt_sight
examples/        synthetic documents (PNG) + hand-written ground truth (*.expected.json)
results/         recorded run: per-example result, raw model trace, scores.json
scripts/         setup, server, run-all, example generator, RESULTS.md generator
tests/           pytest suite (no model needed)
```

## Examples and data

All four documents are synthetic, made by `scripts/make_examples.py`: invented
businesses, addresses and numbers, no personal data, free to share. They cover a
clean A4 invoice, a VAT-inclusive cafe receipt, a blurry, rotated phone photo with a
shadow and the totals cut off, and a bilingual invoice with a day-first date and a
negative discount line.

## License

MIT, see [LICENSE](LICENSE). VisionPsy2 is released by Tether Data, S.A. de C.V.
under Apache 2.0; llama.cpp is MIT. Neither is included in this repository.
