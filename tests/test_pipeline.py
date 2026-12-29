"""Pipeline logic with a scripted fake model, plus replay of the committed runs."""
import json
from pathlib import Path

import pytest

from receipt_sight import pipeline
from receipt_sight.model import Generation

ROOT = Path(__file__).resolve().parent.parent


class FakeModel:
    """Answers by prompt; every token gets probability `p`."""
    model_id, revision, source_revision, dtype, max_pixels = "fake", "0", "0", "-", 0

    def __init__(self, answers, p=0.99):
        self.answers, self.p, self.calls = answers, p, []

    def ask(self, image, prompt, max_new_tokens=0):
        self.calls.append(prompt)
        if prompt == pipeline.EXTRACT_PROMPT:
            text = self.answers["json"]
        elif prompt == pipeline.TRANSCRIBE_PROMPT:
            text = self.answers["page"]
        else:
            field = next(f for f, q in pipeline.QUESTIONS.items() if prompt.startswith(q))
            text = self.answers.get(field, "NOT VISIBLE")
        return Generation(text=text, tokens=[(c, self.p) for c in text])


def run_fake(tmp_path, answers, p=0.99):
    m = FakeModel(answers, p)
    img = tmp_path / "x.png"
    img.write_bytes(b"")
    return pipeline.run(str(img), None, lambda: m), m


def test_clean_document_passes_untouched(tmp_path):
    page = "Shop A\nNo 7  01.02.2027\nTea 2 x 5.00 10.00\nNet 10.00\nVAT 20% 2.00\nTotal EUR 12.00"
    js = json.dumps({"seller": "Shop A", "invoice_number": "7", "date": "01.02.2027",
                     "currency": "EUR", "line_items": [{"description": "Tea", "quantity": 2,
                                                        "unit_price": 5, "amount": 10}],
                     "subtotal": 10, "vat_rate": 20, "vat_amount": 2, "total": 12})
    res, m = run_fake(tmp_path, {"json": js, "page": page, "total": "12.00"})
    assert res["flagged_fields"] == [] and res["corrections"] == []
    assert res["result"]["total"] == 12.0 and res["result"]["date"] == "2027-02-01"
    assert len(m.calls) == 3  # extract, transcribe, always-check total


def test_cut_off_total_becomes_null_and_flagged(tmp_path):
    page = "Shop A\nTea 10.00\nCake 5.00"  # totals are not on the page
    js = json.dumps({"seller": "Shop A", "currency": "USD", "line_items": [
        {"description": "Tea", "quantity": 1, "unit_price": 10, "amount": 10},
        {"description": "Cake", "quantity": 1, "unit_price": 5, "amount": 5}],
        "subtotal": None, "vat_rate": 0, "vat_amount": 0, "total": 14})
    res, _ = run_fake(tmp_path, {"json": js, "page": page, "total": "14.00", "currency": "USD"})
    r = res["result"]
    assert r["total"] is None and r["currency"] is None and r["vat_amount"] is None
    assert {"total", "currency", "vat_amount", "vat_rate"} <= set(res["flagged_fields"])
    assert any(c["field"] == "total" and c["from"] == 14.0 for c in res["corrections"])


def test_targeted_answer_replaces_misread_value(tmp_path):
    page = "Shop A\nTea 10.00\nNet 10.00\nVAT 10% 1.00\nTotal 11.00"
    js = json.dumps({"seller": "Shop A", "line_items": [
        {"description": "Tea", "quantity": 1, "unit_price": 10, "amount": 10}],
        "subtotal": 10, "vat_rate": 10, "vat_amount": 1, "total": 17})
    res, _ = run_fake(tmp_path, {"json": js, "page": page, "total": "11.00"})
    assert res["result"]["total"] == 11.0
    assert any(c["field"] == "total" and c["to"] == 11.0 for c in res["corrections"])


def test_unit_price_copied_from_amount_is_cleared(tmp_path):
    page = "Shop\n2 x Tea 10.00\nTOTAL TRY 10.00"
    js = json.dumps({"seller": "Shop", "line_items": [
        {"description": "Tea", "quantity": 2, "unit_price": 10, "amount": 10}], "total": 10})
    res, _ = run_fake(tmp_path, {"json": js, "page": page, "total": "10.00"})
    assert res["result"]["line_items"][0]["unit_price"] is None
    assert res["result"]["currency"] == "TRY"  # the only currency printed


def test_low_confidence_triggers_question(tmp_path):
    page = "Shop A\nTotal 5.00"
    js = json.dumps({"seller": "Shop A", "total": 5})
    res, m = run_fake(tmp_path, {"json": js, "page": page, "seller": "Shop A", "total": "5.00"},
                      p=0.3)
    assert any(v["field"] == "seller" and "low confidence" in v["why"][0]
               for v in res["verifications"])


def test_trace_replay_needs_no_model(tmp_path):
    page = "Shop A\nTotal 5.00"
    js = json.dumps({"seller": "Shop A", "total": 5})
    m = FakeModel({"json": js, "page": page, "total": "5.00"})
    img = tmp_path / "x.png"
    img.write_bytes(b"")
    trace = tmp_path / "x.trace.json"
    first = pipeline.run(str(img), trace, lambda: m)
    again = pipeline.run(str(img), trace, None)  # no model at all
    assert again["result"] == first["result"] and again["new_model_calls"] == 0


@pytest.mark.parametrize("stem", sorted(p.name[:-len(".trace.json")]
                                         for p in (ROOT / "results").glob("*.trace.json")))
def test_committed_results_replay_exactly(stem):
    """The results in results/ follow from the recorded VisionPsy2 answers."""
    saved = json.loads((ROOT / "results" / f"{stem}.json").read_text())
    res = pipeline.run(str(ROOT / "examples" / f"{stem}.png"),
                       ROOT / "results" / f"{stem}.trace.json", None)
    for k in ("result", "flagged_fields", "corrections", "original_model_answer"):
        assert res[k] == saved[k], k
