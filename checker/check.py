#!/usr/bin/env python3
"""Score receipt-sight results against hand-written ground truth.

Deliberately separate from the extraction code: it imports nothing from
receipt_sight and only reads JSON files, so it can't share a bug with it.

    python checker/check.py --results results --expected examples [--write results/scores.json]

For every example it scores two answers:
  original  the model's first JSON answer, taken as-is (no flags)
  final     the pipeline's result after checks and targeted questions

Each key field ends up in exactly one bucket:
  correct        value matches the ground truth
  safe_flag      value is null or flagged where the document doesn't show it,
                 or the value is wrong but flagged for review
  missed         value is null/flagged although the document shows it clearly
  silent_error   wrong value and NOT flagged (the outcome that costs money)
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

KEY_FIELDS = ["seller", "invoice_number", "date", "currency", "subtotal",
              "vat_rate", "vat_amount", "total"]
NUMERIC = {"subtotal", "vat_rate", "vat_amount", "total"}


def num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = re.sub(r"[^\d.\-]", "", str(v).replace(",", ""))
    try:
        return float(s)
    except ValueError:
        return None


def norm_text(v):
    if v is None:
        return None
    s = re.sub(r"^\s*\d+\s*[x×]\s+", "", str(v))  # "2 x Bread" -> "Bread"
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


def same(field, got, exp):
    if got is None or exp is None:
        return False
    if field in NUMERIC or field in ("quantity", "unit_price", "amount"):
        g, e = num(got), num(exp)
        return g is not None and e is not None and abs(g - e) <= 0.011
    if field == "description":
        a, b = norm_text(got), norm_text(exp)
        return bool(a) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85
    if field == "invoice_number":
        return str(got).lstrip("#").strip().casefold() == str(exp).casefold()
    return norm_text(got) == norm_text(exp)


def bucket(field, got, exp, flagged, hidden):
    if exp is None:  # not readable on the document
        if got is None or flagged:
            return "safe_flag"
        if hidden is not None and same(field, got, hidden):
            return "correct"  # read a partly visible value right
        return "silent_error"
    if same(field, got, exp):
        return "correct"
    if flagged:
        return "safe_flag" if got is not None else "missed"
    return "missed" if got is None else "silent_error"


def score_items(got_items, exp_items, flagged_items, unit_price_printed=True):
    out = {"expected": len(exp_items), "returned": len(got_items or []),
           "correct_lines": 0, "silent_error_lines": 0, "flagged_lines": 0}
    got_items = got_items or []
    for i, e in enumerate(exp_items):
        g = got_items[i] if i < len(got_items) else None
        flagged = i in flagged_items
        if g is None:
            continue
        ok = all(same(k, g.get(k), e.get(k)) for k in ("description", "quantity", "amount"))
        up = g.get("unit_price")
        if not (up is None and not unit_price_printed) and not same("unit_price", up, e.get("unit_price")):
            ok = False
        if ok:
            out["correct_lines"] += 1
        elif flagged:
            out["flagged_lines"] += 1
        else:
            out["silent_error_lines"] += 1
    extra = max(0, len(got_items) - len(exp_items))
    out["silent_error_lines"] += extra
    return out


def score(answer, flagged_fields, expected):
    flagged_fields = set(flagged_fields or [])
    hidden = expected.get("true_values_hidden", {})
    fields = {}
    for f in KEY_FIELDS:
        fields[f] = bucket(f, answer.get(f), expected.get(f), f in flagged_fields, hidden.get(f))
    flagged_items = {int(m.group(1)) for x in flagged_fields
                     if (m := re.fullmatch(r"line_items\[(\d+)\]", x))}
    items = score_items(answer.get("line_items"), expected.get("line_items", []), flagged_items,
                        expected.get("unit_price_printed", True))
    counts = {b: sum(1 for v in fields.values() if v == b)
              for b in ("correct", "safe_flag", "missed", "silent_error")}
    return {"fields": fields, "counts": counts, "line_items": items}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--expected", default="examples")
    ap.add_argument("--write", default=None)
    a = ap.parse_args(argv)

    report, missing = {}, []
    for exp_path in sorted(Path(a.expected).glob("*.expected.json")):
        stem = exp_path.name[: -len(".expected.json")]
        res_path = Path(a.results) / f"{stem}.json"
        if not res_path.exists():
            missing.append(stem)
            continue
        expected = json.loads(exp_path.read_text())
        res = json.loads(res_path.read_text())
        report[stem] = {
            "original": score(res["original_model_answer"]["parsed"], [], expected),
            "final": score(res["result"], res.get("flagged_fields"), expected),
        }

    tot = {k: {"correct": 0, "safe_flag": 0, "missed": 0, "silent_error": 0,
               "correct_lines": 0, "silent_error_lines": 0, "lines": 0}
           for k in ("original", "final")}
    print(f"{'example':<28}{'answer':<10}{'correct':>8}{'flagged':>8}{'missed':>8}"
          f"{'silent':>8}{'lines ok':>10}{'bad lines':>10}")
    for stem, r in report.items():
        for k in ("original", "final"):
            c, it = r[k]["counts"], r[k]["line_items"]
            for b in c:
                tot[k][b] += c[b]
            tot[k]["correct_lines"] += it["correct_lines"]
            tot[k]["silent_error_lines"] += it["silent_error_lines"]
            tot[k]["lines"] += it["expected"]
            print(f"{stem:<28}{k:<10}{c['correct']:>8}{c['safe_flag']:>8}{c['missed']:>8}"
                  f"{c['silent_error']:>8}{str(it['correct_lines']) + '/' + str(it['expected']):>10}"
                  f"{it['silent_error_lines']:>10}")
    n = len(report) * len(KEY_FIELDS)
    for k in ("original", "final"):
        t = tot[k]
        print(f"TOTAL {k}: {t['correct']}/{n} key fields correct, {t['silent_error']} silent errors, "
              f"{t['safe_flag']} flagged, {t['missed']} missed; line items {t['correct_lines']}/"
              f"{t['lines']} correct, {t['silent_error_lines']} silently wrong")
    if missing:
        print("missing results for:", ", ".join(missing), file=sys.stderr)
    if a.write:
        Path(a.write).write_text(json.dumps({"per_example": report, "totals": tot,
                                             "key_fields_per_example": len(KEY_FIELDS)},
                                            indent=2) + "\n")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
