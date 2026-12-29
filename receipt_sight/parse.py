"""Turn the model's text into a typed record, and score each field.

Pure Python, no model needed, so it is fully unit-tested.
"""
from __future__ import annotations

import json
import re
from datetime import date

TOP_FIELDS = ["seller", "invoice_number", "date", "currency", "subtotal",
              "vat_rate", "vat_amount", "total"]
MONEY_FIELDS = ["subtotal", "vat_amount", "total"]
ITEM_FIELDS = ["description", "quantity", "unit_price", "amount"]
NULL_WORDS = {"", "null", "none", "n/a", "na", "not visible", "unknown", "-", "?"}


def extract_json(text: str) -> dict | None:
    """First JSON object in the text (tolerates ```json fences and chatter)."""
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    return None


def to_number(v) -> float | None:
    """'1,234.50', '1.234,50', '€ 12', 12 -> float. None when not a number."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s.lower() in NULL_WORDS:
        return None
    s = re.sub(r"[^\d,.\-]", "", s)
    if not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):  # 1.234,50
            s = s.replace(".", "").replace(",", ".")
        else:  # 1,234.50
            s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = head.replace(",", "") + ("." if len(tail) in (1, 2) else "") + tail
    try:
        return float(s)
    except ValueError:
        return None


_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def to_iso_date(v) -> str | None:
    """Normalise common printed date formats to YYYY-MM-DD (day-first for dd.mm.yyyy)."""
    if v is None:
        return None
    s = str(v).strip()
    if s.lower() in NULL_WORDS:
        return None
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", s)
        if m:
            d, mo, y = map(int, m.groups())
            y += 2000 if y < 100 else 0
        else:
            m = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?\s+(\d{4})", s)
            if not m or m.group(2).lower() not in _MONTHS:
                return None
            d, mo, y = int(m.group(1)), _MONTHS[m.group(2).lower()], int(m.group(3))
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


_SYMBOLS = {"€": "EUR", "£": "GBP", "₺": "TRY", "TL": "TRY"}


def to_currency(v) -> str | None:
    """ISO-like 3-letter code; a few unambiguous symbols are mapped. Else None."""
    s = clean_str(v)
    if s is None:
        return None
    s = s.strip().upper()
    s = _SYMBOLS.get(s, s)
    return s if len(s) == 3 and s.isalpha() else None


def clean_str(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return None if s.lower() in NULL_WORDS else s


def normalise(raw: dict | None) -> dict:
    """Coerce the model's JSON into the fixed schema; unknown keys are dropped."""
    raw = raw or {}
    rec = {
        "seller": clean_str(raw.get("seller")),
        "invoice_number": clean_str(raw.get("invoice_number")),
        "date": to_iso_date(raw.get("date")),
        "currency": (clean_str(raw.get("currency")) or None),
        "subtotal": to_number(raw.get("subtotal")),
        "vat_rate": to_number(raw.get("vat_rate")),
        "vat_amount": to_number(raw.get("vat_amount")),
        "total": to_number(raw.get("total")),
        "line_items": [],
    }
    rec["currency"] = to_currency(rec["currency"])
    if rec["invoice_number"]:
        rec["invoice_number"] = rec["invoice_number"].lstrip("#").strip()
    items = raw.get("line_items")
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            rec["line_items"].append({
                "description": clean_str(it.get("description")),
                "quantity": to_number(it.get("quantity")),
                "unit_price": to_number(it.get("unit_price")),
                "amount": to_number(it.get("amount")),
            })
    return rec


# ------------------------------------------------------------- confidence
def token_offsets(tokens):
    """Character start offset of every token in the joined text."""
    offs, pos = [], 0
    for piece, _ in tokens:
        offs.append(pos)
        pos += len(piece)
    return offs


def span_confidence(tokens, start: int, end: int) -> float | None:
    """Lowest probability of any token overlapping text[start:end]."""
    if start < 0 or end <= start:
        return None
    probs, pos = [], 0
    for piece, p in tokens:
        a, b = pos, pos + len(piece)
        if b > start and a < end and piece.strip():
            probs.append(p)
        pos = b
    return min(probs) if probs else None


_VALUE = r'\s*:\s*("(?:[^"\\]|\\.)*"|-?[\d.,]+|null|true|false)'


def field_confidences(text: str, tokens) -> dict:
    """Per-field confidence: the weakest token the model emitted for that value.

    Top-level fields are found by key; line-item fields are matched in order,
    so the n-th "amount" belongs to the n-th item.
    """
    joined = "".join(t for t, _ in tokens)
    # The model text was stripped; align on the joined token text instead.
    src = joined if joined.strip() == text.strip() else text
    conf: dict = {"line_items": []}
    items_at = src.find('"line_items"')
    items_end = src.find("]", items_at) if items_at != -1 else -1
    for f in TOP_FIELDS:
        for m in re.finditer(r'"%s"%s' % (re.escape(f), _VALUE), src):
            if items_at != -1 and items_at < m.start() < items_end:
                continue
            conf[f] = span_confidence(tokens, m.start(1), m.end(1))
            break
        else:
            conf[f] = None
    if items_at != -1:
        block = src[items_at:items_end if items_end != -1 else len(src)]
        per_field = {}
        for f in ITEM_FIELDS:
            per_field[f] = [span_confidence(tokens, items_at + m.start(1), items_at + m.end(1))
                            for m in re.finditer(r'"%s"%s' % (f, _VALUE), block)]
        n = max((len(v) for v in per_field.values()), default=0)
        for i in range(n):
            conf["line_items"].append({f: (per_field[f][i] if i < len(per_field[f]) else None)
                                       for f in ITEM_FIELDS})
    return conf
