#!/usr/bin/env python3
"""Generate the synthetic example documents in examples/.

Every business, address, number and item here is made up. No real person,
company or customer data is used, so the images can be shared freely.

    python scripts/make_examples.py

Writes, for each example, <name>.png and <name>.expected.json (the ground
truth the checker compares against). The script is deterministic.
"""
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    if bold:
        name += "-Bold"
    try:
        return ImageFont.truetype(str(FONT_DIR / f"{name}.ttf"), size)
    except OSError:  # fall back to Pillow's bundled font
        return ImageFont.load_default(size)


def money(x):
    return f"{x:,.2f}"


def save(name, img, expected):
    OUT.mkdir(exist_ok=True)
    img.save(OUT / f"{name}.png", optimize=True)
    (OUT / f"{name}.expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- 1. invoice
def invoice_clean():
    W, H = 1240, 1754  # A4 at 150 dpi
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 150], fill=(32, 64, 120))
    d.text((80, 45), "Northwind Office Supply Ltd.", font=font(44, True), fill="white")
    d.text((80, 230), "12 Harbour Road, Unit 4, Brightwater", font=font(24), fill="black")
    d.text((80, 265), "VAT No: GB 000 1234 56", font=font(24), fill="black")
    d.text((820, 210), "INVOICE", font=font(52, True), fill=(32, 64, 120))
    d.text((820, 290), "Invoice No: INV-2027-0042", font=font(24), fill="black")
    d.text((820, 325), "Date: 04 Jan 2027", font=font(24), fill="black")
    d.text((80, 360), "Bill to: Example Studio (demo customer)", font=font(24), fill="black")

    items = [("A4 copy paper, 500 sheets", 10, 4.50),
             ("Black ballpoint pens, box of 50", 2, 12.00),
             ("Desk organiser, bamboo", 1, 23.90)]
    y = 470
    cols = [80, 700, 860, 1040]
    d.rectangle([60, y - 10, W - 60, y + 40], fill=(230, 236, 245))
    for x, t in zip(cols, ["Description", "Qty", "Unit price", "Amount"]):
        d.text((x, y), t, font=font(24, True), fill="black")
    y += 70
    lines, subtotal = [], 0.0
    for desc, qty, unit in items:
        amt = round(qty * unit, 2)
        subtotal += amt
        lines.append({"description": desc, "quantity": qty, "unit_price": unit, "amount": amt})
        for x, t in zip(cols, [desc, str(qty), money(unit), money(amt)]):
            d.text((x, y), t, font=font(24), fill="black")
        y += 55
    subtotal = round(subtotal, 2)
    vat = round(subtotal * 0.20, 2)
    total = round(subtotal + vat, 2)
    y += 40
    d.line([700, y, W - 60, y], fill="black", width=2)
    y += 20
    for label, val, b in [("Subtotal", subtotal, False), ("VAT 20%", vat, False),
                          ("Total (EUR)", total, True)]:
        d.text((760, y), label, font=font(26, b), fill="black")
        d.text((1040, y), money(val), font=font(26, b), fill="black")
        y += 50
    d.text((80, 1600), "Payment due within 30 days. Thank you for your business.",
           font=font(22), fill=(90, 90, 90))
    expected = {
        "seller": "Northwind Office Supply Ltd.",
        "invoice_number": "INV-2027-0042",
        "date": "2027-01-04",
        "currency": "EUR",
        "line_items": lines,
        "subtotal": subtotal,
        "vat_rate": 20,
        "vat_amount": vat,
        "total": total,
        "notes": "Clean, printed A4 invoice. Every field is visible.",
    }
    save("01_invoice_clean", img, expected)


# ----------------------------------------------------------- 2. cafe receipt
def receipt_lines(seller, addr, date_str, time_str, receipt_no, items, vat_rate, currency):
    """Thermal-receipt text. Prices include VAT, as on most retail receipts."""
    w = 32
    out = [seller.center(w), addr.center(w), "-" * w,
           f"Receipt {receipt_no}".ljust(16) + f"{date_str} {time_str}".rjust(16), "-" * w]
    total, lines = 0.0, []
    for desc, qty, unit in items:
        amt = round(qty * unit, 2)
        total += amt
        lines.append({"description": desc, "quantity": qty, "unit_price": unit, "amount": amt})
        out.append(f"{qty} x {desc}"[:22].ljust(22) + money(amt).rjust(10))
    total = round(total, 2)
    vat = round(total * vat_rate / (100 + vat_rate), 2)
    net = round(total - vat, 2)
    out += ["-" * w,
            "Net".ljust(22) + money(net).rjust(10),
            f"VAT {vat_rate}% incl.".ljust(22) + money(vat).rjust(10),
            f"TOTAL {currency}".ljust(22) + money(total).rjust(10),
            "-" * w, "CARD".ljust(22) + money(total).rjust(10), "",
            "Thank you, see you again!".center(w)]
    return out, lines, net, vat, total


def draw_receipt(text_lines, size=26):
    f = font(size, mono=True)
    lh = int(size * 1.45)
    W = int(size * 0.62 * 34) + 60
    H = lh * len(text_lines) + 120
    img = Image.new("RGB", (W, H), (250, 248, 242))
    d = ImageDraw.Draw(img)
    for i, t in enumerate(text_lines):
        bold = i == 0 or t.startswith("TOTAL")
        d.text((30, 60 + i * lh), t, font=font(size, bold=bold, mono=True) if bold else f,
               fill=(30, 30, 30))
    return img


def receipt_cafe():
    items = [("Flat white", 2, 85.00), ("Simit", 3, 25.00), ("Cheesecake slice", 1, 140.00)]
    text, lines, net, vat, total = receipt_lines(
        "LUMEN BAKERY & CAFE", "Demo Street 7, Sample Town", "03.01.2027", "09:41",
        "#1187", items, 10, "TRY")
    img = draw_receipt(text)
    expected = {
        "seller": "LUMEN BAKERY & CAFE",
        "invoice_number": "1187",
        "date": "2027-01-03",
        "currency": "TRY",
        "line_items": lines,
        "subtotal": net,
        "vat_rate": 10,
        "vat_amount": vat,
        "total": total,
        "unit_price_printed": False,
        "notes": "Thermal receipt; prices include VAT, so subtotal is the net amount. "
                 "Unit prices are not printed (only quantity and line amount).",
    }
    save("02_receipt_cafe", img, expected)


# ------------------------------------------- 3. blurry, cut-off phone photo
def receipt_blurry_partial():
    items = [("Whole milk 1L", 2, 32.50), ("Eggs x10", 1, 89.90), ("Tomatoes kg", 1, 46.75),
             ("Olive oil 1L", 1, 389.00), ("Bread", 2, 15.00)]
    text, lines, net, vat, total = receipt_lines(
        "GREENLEAF MARKET", "Example Ave 21, Demo City", "05.01.2027", "18:12",
        "#55302", items, 1, "TRY")
    paper = draw_receipt(text, size=24)
    # A phone photo: receipt on a dark desk, slightly rotated, out of focus,
    # with the bottom (totals) cut off by the frame and a thumb-shaped shadow.
    rng = random.Random(7)
    bg = Image.new("RGB", (paper.width + 200, 492), (70, 60, 52))
    rot = paper.rotate(4, expand=True, fillcolor=(70, 60, 52))
    bg.paste(rot, (90, 30))
    d = ImageDraw.Draw(bg, "RGBA")
    d.ellipse([bg.width - 260, bg.height - 230, bg.width + 80, bg.height + 120],
              fill=(40, 30, 25, 170))
    px = bg.load()
    for _ in range(bg.width * bg.height // 30):
        x, y = rng.randrange(bg.width), rng.randrange(bg.height)
        r, g, b = px[x, y]
        n = rng.randint(-25, 25)
        px[x, y] = (max(0, min(255, r + n)), max(0, min(255, g + n)), max(0, min(255, b + n)))
    img = bg.filter(ImageFilter.GaussianBlur(2.2)).resize(
        (bg.width * 2 // 3, bg.height * 2 // 3), Image.BILINEAR)
    # Which fields stay readable is a property of the image, recorded by hand
    # after looking at it: the header and items are blurred but legible,
    # everything from the "Net" line down is outside the frame.
    expected = {
        "seller": "GREENLEAF MARKET",
        "invoice_number": "55302",
        "date": "2027-01-05",
        "currency": None,
        "line_items": lines,
        "subtotal": None,
        "vat_rate": None,
        "vat_amount": None,
        "total": None,
        "unit_price_printed": False,
        "must_flag": ["subtotal", "vat_rate", "vat_amount", "total", "currency"],
        "true_values_hidden": {"subtotal": net, "vat_rate": 1, "vat_amount": vat,
                                      "total": total, "currency": "TRY"},
        "notes": "Blurry phone photo, rotated 4 degrees; a shadow covers the right edge and "
                 "the totals are cut off the bottom (only the top half of the Net line shows). "
                 "The right answer for the cut-off fields is null plus a flag, not a guess.",
    }
    save("03_receipt_blurry_partial", img, expected)


# ------------------------------------- 4. invoice with discount and two rates
def invoice_discount():
    W, H = 1240, 1500
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((80, 70), "Brightline Repairs GmbH", font=font(40, True), fill="black")
    d.text((80, 130), "Musterweg 3, Beispielstadt", font=font(22), fill="black")
    d.text((860, 70), "Rechnung / Invoice", font=font(28, True), fill="black")
    d.text((860, 120), "No. R-88013", font=font(22), fill="black")
    d.text((860, 155), "Datum: 28.12.2026", font=font(22), fill="black")
    items = [("Laptop screen replacement", 1, 180.00),
             ("Labour (hours)", 2, 45.00),
             ("Discount (loyal customer)", 1, -20.00)]
    y = 300
    cols = [80, 720, 880, 1040]
    for x, t in zip(cols, ["Item", "Qty", "Price", "Line total"]):
        d.text((x, y), t, font=font(22, True), fill="black")
    d.line([80, y + 35, W - 80, y + 35], fill="black", width=1)
    y += 60
    lines, subtotal = [], 0.0
    for desc, qty, unit in items:
        amt = round(qty * unit, 2)
        subtotal += amt
        lines.append({"description": desc, "quantity": qty, "unit_price": unit, "amount": amt})
        for x, t in zip(cols, [desc, str(qty), money(unit), money(amt)]):
            d.text((x, y), t, font=font(22), fill="black")
        y += 48
    subtotal = round(subtotal, 2)
    vat = round(subtotal * 0.19, 2)
    total = round(subtotal + vat, 2)
    y += 50
    for label, val, b in [("Net amount", subtotal, False), ("VAT 19%", vat, False),
                          ("Amount due EUR", total, True)]:
        d.text((720, y), label, font=font(24, b), fill="black")
        d.text((1040, y), money(val), font=font(24, b), fill="black")
        y += 45
    expected = {
        "seller": "Brightline Repairs GmbH",
        "invoice_number": "R-88013",
        "date": "2026-12-28",
        "currency": "EUR",
        "line_items": lines,
        "subtotal": subtotal,
        "vat_rate": 19,
        "vat_amount": vat,
        "total": total,
        "notes": "Bilingual header, day-first date and a negative discount line.",
    }
    save("04_invoice_discount", img, expected)


if __name__ == "__main__":
    invoice_clean()
    receipt_cafe()
    receipt_blurry_partial()
    invoice_discount()
