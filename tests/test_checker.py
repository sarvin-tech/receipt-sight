import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check", ROOT / "checker" / "check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

EXP = {"seller": "Shop", "invoice_number": "7", "date": "2027-01-01", "currency": None,
       "subtotal": 10.0, "vat_rate": 20, "vat_amount": 2.0, "total": None,
       "true_values_hidden": {"total": 12.0, "currency": "EUR"},
       "line_items": [{"description": "Tea", "quantity": 2, "unit_price": 5.0, "amount": 10.0}]}


def test_buckets():
    ans = {"seller": "SHOP", "invoice_number": "#7", "date": "2027-01-01", "currency": "USD",
           "subtotal": 11.0, "vat_rate": None, "vat_amount": 2.0, "total": 12.0,
           "line_items": [{"description": "2 x Tea", "quantity": 2, "unit_price": 5, "amount": 10}]}
    s = check.score(ans, ["subtotal"], EXP)
    f = s["fields"]
    assert f["seller"] == f["invoice_number"] == f["date"] == f["vat_amount"] == "correct"
    assert f["currency"] == "silent_error"   # guessed a currency that is not printed
    assert f["subtotal"] == "safe_flag"      # wrong but flagged
    assert f["vat_rate"] == "missed"         # printed, but returned null
    assert f["total"] == "correct"           # partly visible value read right
    assert s["line_items"]["correct_lines"] == 1


def test_null_for_unreadable_field_is_safe_without_flag():
    ans = dict(EXP, currency="USD", line_items=[])  # total stays null, as on the page
    s = check.score(ans, [], EXP)
    assert s["fields"]["total"] == "safe_flag"
    assert s["counts"]["silent_error"] == 1 and s["counts"]["correct"] == 6


def test_cli_on_committed_results(tmp_path):
    out = tmp_path / "s.json"
    rc = check.main(["--results", str(ROOT / "results"), "--expected", str(ROOT / "examples"),
                     "--write", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["totals"]["final"]["silent_error"] == 0
