"""Synthetic benchmark documents rendered with Pillow + system TrueType fonts.

Each generator returns a dict with the grayscale image array, ground-truth regions
(in reading order), ground-truth Markdown, tables (HTML) and formulas (LaTeX).
Ground truth is only used for scoring; the recognizers only see pixels.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .glyph_ocr import find_font

PAGE_W = 1240
BODY = 26
TITLE = 40
SMALL = 17  # super/subscript size


def _font(size, bold=False):
    return ImageFont.truetype(find_font(bold), size)


def _new(w, h):
    img = Image.new("L", (w, h), 255)
    return img, ImageDraw.Draw(img)


def _text(d, xy, s, size=BODY, bold=False):
    d.text(xy, s, font=_font(size, bold), fill=0)


def _tw(s, size=BODY, bold=False):
    return _font(size, bold).getlength(s)


def _center(d, cx, y, s, size=BODY, bold=False):
    _text(d, (cx - _tw(s, size, bold) / 2, y), s, size, bold)


def _arr(img):
    return np.asarray(img, dtype=np.uint8)


# ------------------------------------------------------------------ formulas
def draw_formula(d, cx, cy, spec, size=BODY):
    """Draw a formula spec centered at (cx, cy). spec is a list of atoms:
    str -> plain token (may contain '^x' / '_x' markers after a base char)
    ('frac', num, den)
    Returns nothing. Markers: 'x^2' means superscript 2, 'a_1' subscript 1.
    """
    w, asc, desc = _measure_formula(spec, size)
    _draw_formula(d, cx - w / 2, cy, spec, size)
    return w


def _atoms(tok):
    """Parse 'x^2' style markers into [(char, script)] where script in {None,'^','_'}."""
    out = []
    i = 0
    while i < len(tok):
        ch = tok[i]
        if ch in "^_" and out:
            out.append((tok[i + 1], ch))
            i += 2
            continue
        out.append((ch, None))
        i += 1
    return out


def _measure_formula(spec, size):
    f = _font(size)
    adv = f.getlength("M")
    w = 0
    for item in spec:
        if isinstance(item, tuple) and item[0] == "frac":
            wn = _measure_formula(item[1], size)[0]
            wd = _measure_formula(item[2], size)[0]
            w += max(wn, wd) + adv * 0.6
        else:
            for ch, sc in _atoms(item):
                if ch == " ":
                    w += adv
                elif sc:
                    w += _font(SMALL if size == BODY else int(size * 0.66)).getlength(ch) + adv * 0.1
                else:
                    w += adv
    return w, size, 0


def _draw_formula(d, x, cy, spec, size):
    """Draw spec with left x and vertical centre cy. Returns width."""
    f = _font(size)
    adv = f.getlength("M")
    asc, desc = f.getmetrics()
    # baseline so that the x-height centre is near cy
    baseline = cy + size * 0.27
    x0 = x
    ssize = int(round(size * 0.66))
    for item in spec:
        if isinstance(item, tuple) and item[0] == "frac":
            wn = _measure_formula(item[1], size)[0]
            wd = _measure_formula(item[2], size)[0]
            fw = max(wn, wd) + adv * 0.6
            bar_y = cy
            d.rectangle([x, bar_y - 1, x + fw, bar_y + 1], fill=0)
            _draw_formula(d, x + (fw - wn) / 2, bar_y - size * 0.95, item[1], size)
            _draw_formula(d, x + (fw - wd) / 2, bar_y + size * 0.95, item[2], size)
            x += fw
        else:
            for ch, sc in _atoms(item):
                if ch == " ":
                    x += adv
                elif sc == "^":
                    fs = _font(ssize)
                    d.text((x, baseline - size * 0.45 - fs.getmetrics()[0]), ch, font=fs, fill=0)
                    x += fs.getlength(ch) + adv * 0.1
                elif sc == "_":
                    fs = _font(ssize)
                    d.text((x, baseline + size * 0.28 - fs.getmetrics()[0]), ch, font=fs, fill=0)
                    x += fs.getlength(ch) + adv * 0.1
                else:
                    d.text((x, baseline - asc), ch, font=f, fill=0)
                    x += adv
    return x - x0


def render_formula_crop(spec, size=BODY, pad=30):
    w = _measure_formula(spec, size)[0]
    W = int(w + 2 * pad)
    H = int(size * 5 + 2 * pad)
    img, d = _new(W, H)
    _draw_formula(d, pad, H / 2, spec, size)
    a = _arr(img)
    ys, xs = np.nonzero(a < 128)
    a = a[max(0, ys.min() - 12): ys.max() + 13, max(0, xs.min() - 12): xs.max() + 13]
    return a


# ------------------------------------------------------------------ tables
def draw_table(d, x, y, col_w, row_h, cells, lw=2):
    """cells: list of dict(r, c, rowspan, colspan, text, header).
    Grid has nrows x ncols inferred from cells. Draws borders only where cells separate."""
    nrows = max(c["r"] + c.get("rowspan", 1) for c in cells)
    ncols = max(c["c"] + c.get("colspan", 1) for c in cells)
    xs = [x + i * col_w for i in range(ncols + 1)]
    ys = [y + i * row_h for i in range(nrows + 1)]
    owner = {}
    for idx, c in enumerate(cells):
        for r in range(c["r"], c["r"] + c.get("rowspan", 1)):
            for cc in range(c["c"], c["c"] + c.get("colspan", 1)):
                owner[(r, cc)] = idx
    # horizontal borders between row r-1 and r at column cc (r from 0..nrows)
    for r in range(nrows + 1):
        for cc in range(ncols):
            above = owner.get((r - 1, cc))
            below = owner.get((r, cc))
            if r == 0 or r == nrows or above != below:
                d.rectangle([xs[cc], ys[r] - lw // 2, xs[cc + 1] + lw - 1, ys[r] + (lw - 1) // 2], fill=0)
    for cc in range(ncols + 1):
        for r in range(nrows):
            left = owner.get((r, cc - 1))
            right = owner.get((r, cc))
            if cc == 0 or cc == ncols or left != right:
                d.rectangle([xs[cc] - lw // 2, ys[r], xs[cc] + (lw - 1) // 2, ys[r + 1] + lw - 1], fill=0)
    for c in cells:
        rs, cs = c.get("rowspan", 1), c.get("colspan", 1)
        cx = (xs[c["c"]] + xs[c["c"] + cs]) / 2
        cy0 = ys[c["r"]]
        ch = rs * row_h
        bold = c.get("header", False)
        size = c.get("size", BODY)
        f = _font(size, bold)
        asc, desc = f.getmetrics()
        ty = cy0 + (ch - (asc + desc)) / 2 + 2
        d.text((cx - f.getlength(c["text"]) / 2, ty), c["text"], font=f, fill=0)
    return xs[-1], ys[-1]


def cells_to_html(cells):
    nrows = max(c["r"] + c.get("rowspan", 1) for c in cells)
    by_row = {}
    for c in cells:
        by_row.setdefault(c["r"], []).append(c)
    out = ["<table>"]
    for r in range(nrows):
        out.append("<tr>")
        for c in sorted(by_row.get(r, []), key=lambda c: c["c"]):
            tag = "th" if c.get("header") else "td"
            attrs = ""
            if c.get("rowspan", 1) > 1:
                attrs += f' rowspan="{c["rowspan"]}"'
            if c.get("colspan", 1) > 1:
                attrs += f' colspan="{c["colspan"]}"'
            out.append(f"<{tag}{attrs}>{c['text']}</{tag}>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


# ------------------------------------------------------------------ documents
def _para(d, x, y, lines, size=BODY, lh=None):
    lh = lh or int(size * 1.55)
    for i, ln in enumerate(lines):
        _text(d, (x, y + i * lh), ln, size)
    return y + len(lines) * lh


def doc_two_column_paper():
    img, d = _new(PAGE_W, 1180)
    title = "Two-Stage Document Parsing"
    _center(d, PAGE_W / 2, 50, title, TITLE, True)
    left = ["Abstract", "We study document parsing", "with a layout stage and a", "recognition stage. The layout", "stage finds regions and the", "reading order of columns."]
    right = ["Method", "Each region is cropped and", "read by the recognizer.", "Tables become HTML and", "formulas become LaTeX in", "the final Markdown output."]
    _para(d, 80, 170, left)
    _para(d, 680, 170, right)
    left2 = ["Results show that column", "order matters for reading.", "A flat scan mixes the two", "columns line by line."]
    right2 = ["We evaluate on synthetic", "pages with known order,", "tables and formulas, and", "report edit distances."]
    y2 = 170 + len(left) * int(BODY * 1.55) + 40
    _para(d, 80, y2, left2)
    _para(d, 680, y2, right2)
    fy = y2 + len(left2) * int(BODY * 1.55) + 90
    spec = ["E = mc^2"]
    draw_formula(d, PAGE_W / 2, fy, spec, 32)
    regions = [
        {"kind": "title", "text": title},
        {"kind": "text", "text": "\n".join(left)},
        {"kind": "text", "text": "\n".join(left2)},
        {"kind": "text", "text": "\n".join(right)},
        {"kind": "text", "text": "\n".join(right2)},
        {"kind": "formula", "text": "E = mc^{2}", "latex": "E = mc^{2}"},
    ]
    return {"name": "two_column_paper", "image": _arr(img), "regions": regions}


def doc_financial_merged_table():
    img, d = _new(PAGE_W, 1000)
    title = "Quarterly Financial Summary"
    _center(d, PAGE_W / 2, 50, title, TITLE, True)
    cells = [
        {"r": 0, "c": 0, "colspan": 4, "text": "Financial Summary 2026", "header": True},
        {"r": 1, "c": 0, "text": "Category", "header": True},
        {"r": 1, "c": 1, "text": "Item", "header": True},
        {"r": 1, "c": 2, "text": "Q1", "header": True},
        {"r": 1, "c": 3, "text": "Q2", "header": True},
        {"r": 2, "c": 0, "rowspan": 2, "text": "Income"},
        {"r": 2, "c": 1, "text": "Sales"},
        {"r": 2, "c": 2, "text": "1,250"},
        {"r": 2, "c": 3, "text": "1,480"},
        {"r": 3, "c": 1, "text": "Services"},
        {"r": 3, "c": 2, "text": "640"},
        {"r": 3, "c": 3, "text": "705"},
        {"r": 4, "c": 0, "rowspan": 2, "text": "Cost"},
        {"r": 4, "c": 1, "text": "Salaries"},
        {"r": 4, "c": 2, "text": "520"},
        {"r": 4, "c": 3, "text": "530"},
        {"r": 5, "c": 1, "text": "Rent"},
        {"r": 5, "c": 2, "text": "180"},
        {"r": 5, "c": 3, "text": "180"},
    ]
    x0, y0 = 140, 170
    _, yb = draw_table(d, x0, y0, 240, 64, cells)
    notes = ["Notes: values are in thousand USD.", "Income and Cost span two rows each."]
    _para(d, 140, yb + 50, notes)
    regions = [
        {"kind": "title", "text": title},
        {"kind": "table", "cells": cells, "html": cells_to_html(cells)},
        {"kind": "text", "text": "\n".join(notes)},
    ]
    return {"name": "financial_merged_table", "image": _arr(img), "regions": regions}


def doc_delivery_slip_rowspan():
    img, d = _new(PAGE_W, 1000)
    title = "Delivery Order Slip"
    _center(d, PAGE_W / 2, 50, title, TITLE, True)
    cells = [
        {"r": 0, "c": 0, "text": "Store", "header": True},
        {"r": 0, "c": 1, "text": "Item", "header": True},
        {"r": 0, "c": 2, "text": "Qty", "header": True},
        {"r": 0, "c": 3, "text": "Price", "header": True},
        {"r": 1, "c": 0, "rowspan": 3, "text": "Alpha Mart"},
        {"r": 1, "c": 1, "text": "Apples"},
        {"r": 1, "c": 2, "text": "12"},
        {"r": 1, "c": 3, "text": "36.00"},
        {"r": 2, "c": 1, "text": "Pears"},
        {"r": 2, "c": 2, "text": "8"},
        {"r": 2, "c": 3, "text": "28.00"},
        {"r": 3, "c": 1, "text": "Plums"},
        {"r": 3, "c": 2, "text": "5"},
        {"r": 3, "c": 3, "text": "15.50"},
        {"r": 4, "c": 0, "rowspan": 3, "text": "Beta Foods"},
        {"r": 4, "c": 1, "text": "Rice"},
        {"r": 4, "c": 2, "text": "20"},
        {"r": 4, "c": 3, "text": "90.00"},
        {"r": 5, "c": 1, "text": "Beans"},
        {"r": 5, "c": 2, "text": "6"},
        {"r": 5, "c": 3, "text": "18.00"},
        {"r": 6, "c": 1, "text": "Flour"},
        {"r": 6, "c": 2, "text": "9"},
        {"r": 6, "c": 3, "text": "22.50"},
    ]
    _, yb = draw_table(d, 170, 170, 225, 62, cells)
    notes = ["Each store name spans three item rows.", "Driver: sign after checking quantities."]
    _para(d, 170, yb + 50, notes)
    regions = [
        {"kind": "title", "text": title},
        {"kind": "table", "cells": cells, "html": cells_to_html(cells)},
        {"kind": "text", "text": "\n".join(notes)},
    ]
    return {"name": "delivery_slip_rowspan", "image": _arr(img), "regions": regions}


def doc_mixed_table_and_columns():
    img, d = _new(PAGE_W, 1200)
    title = "Warehouse Throughput Report"
    _center(d, PAGE_W / 2, 50, title, TITLE, True)
    cells = [
        {"r": 0, "c": 0, "text": "Site", "header": True},
        {"r": 0, "c": 1, "text": "Orders", "header": True},
        {"r": 0, "c": 2, "text": "Hours", "header": True},
        {"r": 0, "c": 3, "colspan": 2, "text": "Quality", "header": True},
        {"r": 1, "c": 3, "text": "Pass", "header": True},
        {"r": 1, "c": 4, "text": "Fail", "header": True},
        {"r": 2, "c": 0, "text": "North"},
        {"r": 2, "c": 1, "text": "1,204"},
        {"r": 2, "c": 2, "text": "38"},
        {"r": 2, "c": 3, "text": "98%"},
        {"r": 2, "c": 4, "text": "2%"},
        {"r": 3, "c": 0, "text": "South"},
        {"r": 3, "c": 1, "text": "986"},
        {"r": 3, "c": 2, "text": "35"},
        {"r": 3, "c": 3, "text": "97%"},
        {"r": 3, "c": 4, "text": "3%"},
    ]
    # header cells Site/Orders/Hours span 2 rows
    for c in cells:
        if c["r"] == 0 and c["c"] < 3:
            c["rowspan"] = 2
    _, yb = draw_table(d, 120, 160, 200, 60, cells)
    left = ["Analysis Left", "North handled more orders", "than South in fewer extra", "hours. Pass rates stayed", "above 97% at both sites."]
    right = ["Analysis Right", "Staffing can shift to the", "South site during peaks.", "Next quarter we will add", "one more packing lane."]
    y = yb + 70
    _para(d, 80, y, left)
    _para(d, 680, y, right)
    regions = [
        {"kind": "title", "text": title},
        {"kind": "table", "cells": cells, "html": cells_to_html(cells)},
        {"kind": "text", "text": "\n".join(left)},
        {"kind": "text", "text": "\n".join(right)},
    ]
    return {"name": "mixed_table_and_columns", "image": _arr(img), "regions": regions}


FORMULAS = [
    (["frac_placeholder"],),
]
F1 = [("frac", ["a + b"], ["c"])]
F2 = ["x^2 + y^2 = z^2"]
F3 = ["a_1 + a_2 = S"]
F1_TEX = "\\frac{a + b}{c}"
F2_TEX = "x^{2} + y^{2} = z^{2}"
F3_TEX = "a_{1} + a_{2} = S"


def doc_math_formula_sheet():
    img, d = _new(PAGE_W, 1100)
    title = "Algebra Formula Sheet"
    _center(d, PAGE_W / 2, 50, title, TITLE, True)
    intro = ["Three display formulas are shown below."]
    _para(d, 120, 160, intro)
    specs = [F1, F2, F3]
    texs = [F1_TEX, F2_TEX, F3_TEX]
    regions = [{"kind": "title", "text": title}, {"kind": "text", "text": intro[0]}]
    for i, (sp, tx) in enumerate(zip(specs, texs)):
        draw_formula(d, PAGE_W / 2, 330 + i * 230, sp, 32)
        regions.append({"kind": "formula", "text": tx, "latex": tx})
    return {"name": "math_formula_sheet", "image": _arr(img), "regions": regions}


def region_crops():
    crops = []
    fin = doc_financial_merged_table()["image"]
    # crop table area by finding dark ruling lines
    mask = fin < 128
    cols = np.nonzero(mask.sum(axis=0) > 100)[0]
    rows = np.nonzero(mask.sum(axis=1) > 300)[0]
    t = fin[rows.min() - 10: rows.max() + 11, cols.min() - 10: cols.max() + 11]
    crops.append({"name": "region_table", "kind": "table", "image": t})
    crops.append({"name": "region_formula", "kind": "formula", "image": render_formula_crop(F1, 32)})
    img, d = _new(700, 200)
    lines = ["Region mode reads one crop", "without running layout."]
    _para(d, 20, 20, lines)
    a = _arr(img)
    ys, xs = np.nonzero(a < 128)
    a = a[ys.min() - 10: ys.max() + 11, xs.min() - 10: xs.max() + 11]
    crops.append({"name": "region_text", "kind": "text", "image": a, "text": "\n".join(lines)})
    return crops


def all_documents():
    return [doc_two_column_paper(), doc_financial_merged_table(), doc_delivery_slip_rowspan(),
            doc_mixed_table_and_columns(), doc_math_formula_sheet()]
