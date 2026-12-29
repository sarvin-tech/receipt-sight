from receipt_sight import parse


def test_extract_json_with_fence_and_chatter():
    t = 'Sure!\n```json\n{"seller": "A {b}", "total": "1.00"}\n```\nDone'
    assert parse.extract_json(t) == {"seller": "A {b}", "total": "1.00"}


def test_extract_json_none_when_absent():
    assert parse.extract_json("no json here") is None


def test_to_number_formats():
    assert parse.to_number("1,234.50") == 1234.5
    assert parse.to_number("1.234,50") == 1234.5
    assert parse.to_number("12,5") == 12.5
    assert parse.to_number("€ 9") == 9.0
    assert parse.to_number("-20.00") == -20.0
    assert parse.to_number("null") is None
    assert parse.to_number("abc") is None
    assert parse.to_number(True) is None


def test_to_iso_date_formats():
    assert parse.to_iso_date("03.01.2027") == "2027-01-03"
    assert parse.to_iso_date("04 Jan 2027") == "2027-01-04"
    assert parse.to_iso_date("2026-12-28") == "2026-12-28"
    assert parse.to_iso_date("31.02.2027") is None
    assert parse.to_iso_date("soon") is None


def test_currency_normalisation():
    assert parse.to_currency("eur") == "EUR"
    assert parse.to_currency("TL") == "TRY"
    assert parse.to_currency("000") is None
    assert parse.to_currency(None) is None


def test_normalise_drops_unknown_and_cleans():
    rec = parse.normalise({"seller": " Shop ", "invoice_number": "#12", "currency": "€",
                           "total": "10,00", "extra": 1,
                           "line_items": [{"description": "x", "quantity": "2",
                                           "unit_price": "5", "amount": "10"}, "junk"]})
    assert rec["seller"] == "Shop" and rec["invoice_number"] == "12"
    assert rec["currency"] == "EUR" and rec["total"] == 10.0
    assert "extra" not in rec and len(rec["line_items"]) == 1


def test_field_confidences_takes_weakest_token():
    pieces = ['{"', 'total', '":', ' "', '38', '5', '.00', '"', ', "', 'seller', '":', ' null', '}']
    probs = [1, 1, 1, 1, 0.9, 0.3, 0.99, 1, 1, 1, 1, 0.8, 1]
    tokens = list(zip(pieces, probs))
    text = "".join(pieces)
    conf = parse.field_confidences(text, tokens)
    assert conf["total"] == 0.3
    assert conf["seller"] == 0.8
    assert conf["date"] is None


def test_field_confidences_line_items_in_order():
    text = '{"line_items": [{"amount": "1"}, {"amount": "2"}], "total": "3"}'
    tokens = [(c, 0.5 if c == "2" else 1.0) for c in text]
    conf = parse.field_confidences(text, tokens)
    assert [it["amount"] for it in conf["line_items"]] == [1.0, 0.5]
    assert conf["total"] == 1.0
