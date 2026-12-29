"""Grounding: is an extracted value actually printed on the page?

The model is asked once to transcribe the document line by line. A value it
then puts into the JSON must appear in that transcription. A total of 0.00 or
a currency of "USD" that the model never transcribed is a guess, not a reading.
Pure Python; no model needed.
"""
from __future__ import annotations

import re

CURRENCY_TOKENS = {"EUR": "EUR", "€": "EUR", "USD": "USD", "US$": "USD", "GBP": "GBP",
                   "£": "GBP", "TRY": "TRY", "TL": "TRY", "₺": "TRY", "CHF": "CHF",
                   "AED": "AED", "SAR": "SAR", "PLN": "PLN", "zł": "PLN"}


def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", s).casefold()


def number_forms(x: float) -> list[str]:
    """Ways a printed number can look: 1234.5 -> 1234.50, 1,234.50, 1.234,50, 1234,50, 1234.5 ..."""
    x = abs(x)
    whole, frac = f"{x:.2f}".split(".")
    grouped = f"{int(whole):,}"
    forms = {f"{whole}.{frac}", f"{whole},{frac}", f"{grouped}.{frac}",
             f"{grouped.replace(',', '.')},{frac}"}
    if frac == "00":
        forms |= {whole, grouped}
    elif frac.endswith("0"):
        forms |= {f"{whole}.{frac[0]}", f"{whole},{frac[0]}"}
    return sorted(forms, key=len, reverse=True)


def number_in(text: str, x: float | None) -> bool:
    if x is None:
        return False
    for f in number_forms(x):
        if re.search(r"(?<![\d.,])" + re.escape(f) + r"(?![\d]|[.,]\d)", text):
            return True
    return False


def rate_in(text: str, rate: float | None) -> bool:
    if rate is None:
        return False
    r = f"{rate:g}"
    alts = {r, r.replace(".", ",")}
    return any(re.search(r"(?<![\d.,])%s\s*%%|%%\s*%s(?![\d])" % (re.escape(a), re.escape(a)), text)
               for a in alts)


def currencies_in(text: str) -> set[str]:
    found = set()
    for tok, code in CURRENCY_TOKENS.items():
        if tok.isalpha():
            if re.search(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(tok), text):
                found.add(code)
        elif tok in text:
            found.add(code)
    return found


def text_in(text: str, value: str | None, min_ratio: float = 0.85) -> bool:
    if not value:
        return False
    v, t = _flat(value), _flat(text)
    if v in t:
        return True
    # tolerate one or two misread characters in names (e.g. 1L vs IL)
    import difflib
    for line in t.splitlines() or [t]:
        if difflib.SequenceMatcher(None, v, line.strip()).ratio() >= min_ratio:
            return True
    for i in range(0, max(1, len(t) - len(v) + 1)):
        if difflib.SequenceMatcher(None, v, t[i:i + len(v)]).ratio() >= min_ratio:
            return True
    return False


def grounded(field: str, value, transcript: str, printed: str | None = None) -> bool:
    """True when `value` for `field` can be found in the transcript.

    `printed` is the raw string the model gave in pass 1 (e.g. "03.01.2027"),
    used for dates, whose normalised form is never printed as such.
    """
    if value is None:
        return False
    if field in ("subtotal", "vat_amount", "total", "amount", "unit_price"):
        return number_in(transcript, float(value))
    if field == "vat_rate":
        return rate_in(transcript, float(value))
    if field == "quantity":
        return number_in(transcript, float(value))
    if field == "currency":
        return value in currencies_in(transcript)
    if field == "date":
        return bool(printed) and text_in(transcript, str(printed), 0.9)
    if field == "invoice_number":
        return str(value).casefold() in _flat(transcript)
    return text_in(transcript, str(value))
