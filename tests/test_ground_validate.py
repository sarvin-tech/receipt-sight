from receipt_sight import ground, validate

PAGE = """LUMEN BAKERY & CAFE
Receipt #1187 03.01.2027 09:41
2 x Flat white 170.00
Net 350.00
VAT 10% incl. 35.00
TOTAL TRY 385.00
Discount -20.00
Sum 1.234,50"""


def test_numbers_found_in_common_formats():
    assert ground.number_in(PAGE, 385)
    assert ground.number_in(PAGE, 1234.5)
    assert ground.number_in(PAGE, -20)
    assert not ground.number_in(PAGE, 85)      # not a substring match of 385.00
    assert not ground.number_in(PAGE, 0)
    assert not ground.number_in(PAGE, None)


def test_rate_currency_text():
    assert ground.rate_in(PAGE, 10) and not ground.rate_in(PAGE, 1)
    assert ground.currencies_in(PAGE) == {"TRY"}
    assert ground.currencies_in("Total 12,00 €") == {"EUR"}
    assert ground.text_in(PAGE, "Lumen Bakery & Cafe")
    assert ground.text_in("2 x Whole milk 1L", "Whole milk IL")  # one misread char
    assert not ground.text_in(PAGE, "Northwind")


def test_grounded_by_field():
    assert ground.grounded("total", 385.0, PAGE)
    assert not ground.grounded("vat_amount", 0.0, PAGE)
    assert ground.grounded("currency", "TRY", PAGE)
    assert not ground.grounded("currency", "USD", PAGE)
    assert ground.grounded("date", "2027-01-03", PAGE, printed="03.01.2027")
    assert ground.grounded("invoice_number", "1187", PAGE)


def test_checks_detect_inconsistency():
    rec = {"subtotal": 100.0, "vat_amount": 20.0, "total": 125.0, "vat_rate": 20.0,
           "line_items": [{"quantity": 2, "unit_price": 50.0, "amount": 100.0}]}
    res = {c["name"]: c["ok"] for c in validate.checks(rec)}
    assert res["subtotal + VAT = total"] is False
    assert res["VAT amount matches VAT rate"] is True
    assert res["line amounts add up to subtotal or total"] is True
    assert "total" in validate.failing_fields(validate.checks(rec))


def test_vat_inclusive_receipt_is_consistent():
    rec = {"subtotal": 350.0, "vat_amount": 35.0, "total": 385.0, "vat_rate": 10.0,
           "line_items": [{"quantity": 1, "unit_price": None, "amount": 385.0}]}
    assert all(c["ok"] for c in validate.checks(rec))
