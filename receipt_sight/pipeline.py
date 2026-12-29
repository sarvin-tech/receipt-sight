"""Receipt/invoice photo -> structured JSON, with flags instead of guesses.

Pass 1  VisionPsy2 reads the whole document into a fixed JSON schema.
        Every value gets a confidence: the lowest probability of any token
        the model produced for it.
Ground  VisionPsy2 transcribes the page line by line. A value that does not
        appear in its own transcription is treated as a guess.
Checks  Arithmetic rules (qty x price, sum of lines, subtotal + VAT = total,
        VAT rate) find printed numbers that disagree.
Pass 2  For every key field that is low-confidence, missing or inconsistent
        (and always for the total), VisionPsy2 gets one short, targeted
        question about that field alone, with an explicit "NOT VISIBLE" way out.
Decide  A value is accepted only when it is printed on the page (found in the
        transcription) or the arithmetic confirms it using printed values only.
        Otherwise the field is set to null and flagged, with
        the model's candidate readings kept for a human to look at.
        Every change from the pass-1 answer is recorded as a correction.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import ground, parse, validate

LOW_CONFIDENCE = 0.5  # fixed before looking at results; not tuned on the examples

EXTRACT_PROMPT = (
    "Read this invoice or receipt and return only one JSON object with exactly these keys:\n"
    '"seller" (business that issued it), "invoice_number", "date" (as printed), '
    '"currency" (3-letter code), "line_items" (list of objects with "description", '
    '"quantity", "unit_price", "amount"), "subtotal" (net amount before VAT), '
    '"vat_rate" (percent), "vat_amount", "total" (amount to pay).\n'
    "Write money as plain numbers like 12.50. Copy values exactly as printed. "
    "If a value is not printed, cut off or unreadable, use null. "
    "Do not calculate or guess missing values."
)

TRANSCRIBE_PROMPT = (
    "Transcribe all text printed on this document, line by line, exactly as it appears. "
    "Do not add, correct or complete anything. If a line is cut off or unreadable, "
    "write only the part you can see."
)

QUESTIONS = {
    "total": "What is the total amount to pay printed on this document?",
    "subtotal": "What net amount (subtotal before VAT) is printed on this document?",
    "vat_amount": "What VAT amount is printed on this document?",
    "vat_rate": "What VAT rate in percent is printed on this document?",
    "date": "What date is printed on this document?",
    "seller": "What is the name of the business that issued this document?",
    "invoice_number": "What is the invoice or receipt number printed on this document?",
    "currency": "Which currency code or symbol is printed on this document "
                "(for example next to the total)? Copy it exactly.",
}
ANSWER_RULE = (" Answer with the value only, exactly as printed. If it is cut off, hidden "
               "or not readable in the image, answer exactly: NOT VISIBLE")
NUMERIC = {"total", "subtotal", "vat_amount", "vat_rate"}
ALWAYS_VERIFY = {"total"}


class CachedAsker:
    """Model calls with a JSON trace, so a run can be replayed or resumed.

    The trace keeps each prompt, the raw answer and its token probabilities.
    The model is only loaded when an answer is not in the trace yet.
    """

    def __init__(self, image: str, trace_path: Path | None, model_factory=None,
                 max_new_calls: int | None = None):
        self.image = image
        self.trace_path = trace_path
        self.model_factory = model_factory
        self.model = None
        self.max_new_calls = max_new_calls
        self.new_calls = 0
        self.trace = {"image": Path(image).name, "calls": []}
        if trace_path and trace_path.exists():
            self.trace = json.loads(trace_path.read_text())

    def ask(self, prompt: str, max_new_tokens: int):
        for c in self.trace["calls"]:
            if c["prompt"] == prompt:
                return c
        if self.model_factory is None:
            raise LookupError("answer not in trace and no model available")
        if self.max_new_calls is not None and self.new_calls >= self.max_new_calls:
            raise TimeoutError("call budget for this run used up; run again to resume")
        if self.model is None:
            self.model = self.model_factory()
            self.trace["model"] = {"id": self.model.model_id, "revision": self.model.source_revision,
                                   "dtype": self.model.dtype, "max_pixels": self.model.max_pixels}
        g = self.model.ask(self.image, prompt, max_new_tokens=max_new_tokens)
        call = {"prompt": prompt, "text": g.text, "tokens": g.tokens,
                "seconds": round(g.seconds, 2), "prompt_tokens": g.prompt_tokens}
        self.trace["calls"].append(call)
        self.new_calls += 1
        if self.trace_path:
            self.trace_path.write_text(json.dumps(self.trace, indent=1))
        return call


def _same(field, a, b):
    if a is None or b is None:
        return False
    if field in NUMERIC:
        return abs(a - b) <= 0.011
    return str(a).strip().lower() == str(b).strip().lower()


def _parse_answer(field, text):
    t = text.strip().strip('"').strip()
    if "NOT VISIBLE" in t.upper():
        return "NOT_VISIBLE"
    if field in NUMERIC:
        return parse.to_number(t.replace("%", ""))
    if field == "date":
        return parse.to_iso_date(t)
    if field == "currency":
        return parse.to_currency(t.strip(". "))
    if field == "invoice_number":
        t = t.split(":")[-1].lstrip("#").strip()
    return parse.clean_str(t)


def _supported(rec, field, value, is_grounded, line_amounts_grounded):
    """Printed on the page, or implied by arithmetic over printed values only."""
    if value is None:
        return False
    if is_grounded(field, value):
        return True
    if field not in NUMERIC:
        return False
    trial = dict(rec)
    trial[field] = value
    rel = [c for c in validate.checks(trial) if field in c["fields"]]
    if not rel or not all(c["ok"] for c in rel):
        return False
    for c in rel:
        for other in c["fields"]:
            if other == field or other.startswith("line_items["):
                continue
            if other == "line_items":
                if not line_amounts_grounded:
                    return False
            elif not is_grounded(other, rec.get(other)):
                return False
    return True


def run(image: str, trace_path: Path | None = None, model_factory=None,
        max_new_calls: int | None = None) -> dict:
    t0 = time.time()
    asker = CachedAsker(image, trace_path, model_factory, max_new_calls)

    first = asker.ask(EXTRACT_PROMPT, max_new_tokens=700)
    raw = parse.extract_json(first["text"])
    original = parse.normalise(raw)
    conf = parse.field_confidences(first["text"], first["tokens"])
    rec = json.loads(json.dumps(original))
    transcript = asker.ask(TRANSCRIBE_PROMPT, max_new_tokens=700)["text"]
    printed = {"date": (raw or {}).get("date")}

    def is_grounded(field, value):
        return ground.grounded(field, value, transcript, printed.get(field))

    flags, corrections, verifications = [], [], []
    if raw is None:
        flags.append({"field": "*", "reason": "model answer was not valid JSON"})

    # Line items: a unit price equal to the line amount with quantity > 1 means
    # the unit price was not printed and the model copied the amount.
    for i, it in enumerate(rec["line_items"]):
        q, u, a = it["quantity"], it["unit_price"], it["amount"]
        if q not in (None, 1) and u is not None and a is not None and abs(u - a) < 0.005 \
                and abs(q * u - a) > 0.02:
            it["unit_price"] = None
            corrections.append({"field": f"line_items[{i}].unit_price", "from": u, "to": None,
                                "why": "equals the line amount although quantity is "
                                       f"{q:g}; unit price is not printed"})
    line_amounts_grounded = bool(rec["line_items"]) and all(
        is_grounded("amount", it["amount"]) for it in rec["line_items"])

    bad = validate.failing_fields(validate.checks(rec))
    to_verify = []
    for f in parse.TOP_FIELDS:
        c = conf.get(f)
        reasons = []
        if rec[f] is None:
            reasons.append("missing in pass 1")
        else:
            if c is not None and c < LOW_CONFIDENCE:
                reasons.append(f"low confidence {c:.2f}")
            if not is_grounded(f, rec[f]):
                reasons.append("not found in the page transcription")
        if f in bad:
            reasons.append("fails an arithmetic check")
        if reasons or f in ALWAYS_VERIFY:
            to_verify.append((f, reasons))

    for f, reasons in to_verify:
        call = asker.ask(QUESTIONS[f] + ANSWER_RULE, max_new_tokens=24)
        ans = _parse_answer(f, call["text"])
        if f == "date" and ans not in (None, "NOT_VISIBLE"):
            printed.setdefault("date_answer", call["text"].strip())
        c2 = min((p for t, p in call["tokens"] if t.strip()), default=None)
        verifications.append({"field": f, "why": reasons or ["always checked"],
                              "question": QUESTIONS[f], "answer": call["text"],
                              "parsed": ans, "confidence": c2})
        before = rec[f]

        def support(v):
            if f == "date" and v is not None and v == ans:
                return ground.text_in(transcript, printed.get("date_answer"), 0.9) or \
                    is_grounded(f, v)
            return _supported(rec, f, v, is_grounded, line_amounts_grounded)

        if ans == "NOT_VISIBLE":
            if before is not None and support(before):
                continue  # printed on the page after all; the short answer was the slip
            if before is not None:
                rec[f] = None
                corrections.append({"field": f, "from": before, "to": None,
                                    "why": "not printed on the page (targeted question and "
                                           "transcription agree)"})
            flags.append({"field": f, "reason": "not visible in the image",
                          "candidates": [v for v in [before] if v is not None]})
            continue
        if _same(f, before, ans) and support(before):
            continue  # confirmed
        if ans is not None and not _same(f, before, ans) and support(ans):
            rec[f] = ans
            corrections.append({"field": f, "from": before, "to": ans,
                                "why": "targeted answer is printed on the page"
                                       + (" / matches the arithmetic" if f in NUMERIC else "")})
            continue
        if before is not None and support(before):
            continue  # pass 1 is backed by the page; the short answer was the slip
        cands = []
        for v in (before, ans):
            if v not in (None, "NOT_VISIBLE") and v not in cands:
                cands.append(v)
        if before is not None:
            rec[f] = None
            corrections.append({"field": f, "from": before, "to": None,
                                "why": "not found on the page and nothing confirms it"})
        flags.append({"field": f, "reason": "not confirmed by the page: "
                      + ("; ".join(reasons) or "readings disagree"), "candidates": cands})

    # Currency printed once on the page (e.g. "TOTAL TRY") is a reading, not a guess.
    if rec["currency"] is None:
        found = ground.currencies_in(transcript)
        if len(found) == 1:
            code = found.pop()
            rec["currency"] = code
            flags = [fl for fl in flags if fl["field"] != "currency"]
            corrections.append({"field": "currency", "from": original["currency"], "to": code,
                                "why": "the only currency code/symbol in the page transcription"})

    for i, it in enumerate(rec["line_items"]):
        ic = conf.get("line_items", [])[i] if i < len(conf.get("line_items", [])) else {}
        reasons = [f"low confidence on {k}" for k, v in ic.items()
                   if v is not None and v < LOW_CONFIDENCE and it.get(k) is not None]
        if it["amount"] is not None and not is_grounded("amount", it["amount"]):
            reasons.append("amount not found in the page transcription")
        if reasons:
            flags.append({"field": f"line_items[{i}]", "reason": "; ".join(reasons),
                          "candidates": [it]})
    for c in validate.checks(rec):
        if c["ok"] is False and c["fields"][0].startswith("line_items["):
            flags.append({"field": c["fields"][0], "reason": "quantity x unit price "
                          "does not equal amount", "candidates": []})
    for c in validate.checks(rec):
        if c["ok"] is False and not c["fields"][0].startswith("line_items["):
            for f in c["fields"]:
                if f != "line_items" and rec.get(f) is not None and \
                        f not in {fl["field"] for fl in flags}:
                    flags.append({"field": f, "reason": "fails: " + c["name"], "candidates": [rec[f]]})

    flagged = {fl["field"] for fl in flags}
    return {
        "image": Path(image).name,
        "result": rec,
        "flagged_fields": sorted(flagged),
        "flags": flags,
        "corrections": corrections,
        "checks": validate.checks(rec),
        "original_model_answer": {"text": first["text"], "parsed": original},
        "transcription": transcript,
        "confidence": conf,
        "verifications": verifications,
        "model": asker.trace.get("model"),
        "model_seconds": round(sum(c["seconds"] for c in asker.trace["calls"]), 1),
        "model_calls": len(asker.trace["calls"]),
        "new_model_calls": asker.new_calls,
        "wall_seconds_this_run": round(time.time() - t0, 1),
    }
