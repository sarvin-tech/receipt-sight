"""Arithmetic checks that a real invoice must satisfy.

They never invent a value. They only say which printed numbers disagree,
so the pipeline can flag those fields or ask the model again.
"""
from __future__ import annotations

TOL = 0.02  # money tolerance (rounding on the printed document)


def close(a, b, tol=TOL):
    return a is not None and b is not None and abs(a - b) <= tol + 1e-9


def checks(rec: dict) -> list[dict]:
    """List of {name, ok, fields, detail}. ok is None when a check can't run."""
    out = []
    items = rec.get("line_items") or []
    sub, vat, tot, rate = rec.get("subtotal"), rec.get("vat_amount"), rec.get("total"), rec.get("vat_rate")

    for i, it in enumerate(items):
        q, u, a = it.get("quantity"), it.get("unit_price"), it.get("amount")
        if None in (q, u, a):
            continue
        out.append({"name": f"line {i + 1}: quantity x unit price = amount",
                    "ok": close(q * u, a), "fields": [f"line_items[{i}]"],
                    "detail": f"{q} x {u} = {round(q * u, 2)} vs {a}"})

    amounts = [it.get("amount") for it in items]
    if items and all(a is not None for a in amounts):
        s = round(sum(amounts), 2)
        # Invoices list net prices (sum = subtotal); retail receipts list
        # VAT-inclusive prices (sum = total). Either is valid.
        if sub is not None or tot is not None:
            ok = close(s, sub) or close(s, tot)
            out.append({"name": "line amounts add up to subtotal or total", "ok": ok,
                        "fields": ["line_items", "subtotal", "total"],
                        "detail": f"sum {s} vs subtotal {sub} / total {tot}"})

    if None not in (sub, vat, tot):
        out.append({"name": "subtotal + VAT = total", "ok": close(sub + vat, tot),
                    "fields": ["subtotal", "vat_amount", "total"],
                    "detail": f"{sub} + {vat} = {round(sub + vat, 2)} vs {tot}"})
    if None not in (sub, vat, rate):
        exp = round(sub * rate / 100, 2)
        out.append({"name": "VAT amount matches VAT rate", "ok": close(exp, vat, 0.05),
                    "fields": ["vat_rate", "vat_amount", "subtotal"],
                    "detail": f"{sub} x {rate}% = {exp} vs {vat}"})
    return out


def failing_fields(results: list[dict]) -> set[str]:
    bad = set()
    for c in results:
        if c["ok"] is False:
            bad.update(c["fields"])
    return bad
