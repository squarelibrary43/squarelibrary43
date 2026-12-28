"""Two-stage Mini-DT-OCR pipeline, region mode, naive baseline and overlay renderer."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .glyph_ocr import binarize, find_font, ocr_image, segment_lines
from .layout import analyze_layout
from .table_parser import parse_table
from .formula_parser import parse_formula

COLORS = {"title": (220, 40, 40), "text": (40, 90, 220), "table": (30, 160, 60), "formula": (200, 120, 0)}


@dataclass
class DocumentResult:
    regions: list = field(default_factory=list)
    markdown: str = ""
    json: dict = field(default_factory=dict)
    timing: float = 0.0

    def to_dict(self):
        return {"regions": self.regions, "markdown": self.markdown, "json": self.json, "timing": self.timing}


def _crop(img, bbox, pad=3):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = bbox
    return img[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]


def recognize_region(crop_array, kind: str) -> str:
    """DT-OCR-1.0-style region recognition mode (layout detection skipped)."""
    kind = (kind or "text").lower()
    if kind == "table":
        return parse_table(crop_array)["html"]
    if kind == "formula":
        return parse_formula(crop_array)
    return ocr_image(crop_array)


def _assemble_markdown(regions) -> str:
    parts = []
    for r in regions:
        c = r["content"]
        if r["kind"] == "title":
            parts.append("# " + c.replace("\n", " "))
        elif r["kind"] == "formula":
            parts.append("$$" + c + "$$")
        else:
            parts.append(c)
    return "\n\n".join(parts)


def parse_document(img_array) -> DocumentResult:
    t0 = time.perf_counter()
    img = np.asarray(img_array)
    regions = analyze_layout(img)
    out = []
    for r in regions:
        crop = _crop(img, r["bbox"], pad=4 if r["kind"] == "table" else 2)
        if r["kind"] == "table":
            content = parse_table(crop)["html"]
        elif r["kind"] == "formula":
            content = parse_formula(crop)
        else:
            content = ocr_image(crop)
        out.append({"bbox": [int(v) for v in r["bbox"]], "kind": r["kind"], "order": r["order"], "content": content})
    md = _assemble_markdown(out)
    elapsed = time.perf_counter() - t0
    js = {"regions": out, "markdown": md, "num_regions": len(out)}
    return DocumentResult(out, md, js, elapsed)


def naive_parse_document(img_array) -> DocumentResult:
    """Single-stage baseline: flat top-to-bottom line scan over the full page width.
    Ignores columns, table spans and 2D math layout."""
    t0 = time.perf_counter()
    img = np.asarray(img_array)
    mask = binarize(img)
    # remove long ruling lines so that the flat scan at least reads the glyphs;
    # columns, spans and 2D math layout are still ignored.
    clean = img.copy() if img.ndim == 2 else img.copy()
    H, W = mask.shape
    def longest_runs(flags_2d):
        out = np.zeros(flags_2d.shape[0], int)
        for i, row in enumerate(flags_2d):
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            st = np.nonzero(d == 1)[0]
            en = np.nonzero(d == -1)[0]
            if len(st):
                out[i] = int((en - st).max())
        return out
    hrun = longest_runs(mask)
    vrun = longest_runs(mask.T)
    min_h = max(60, int(0.12 * W))
    min_v = max(40, int(0.04 * H))
    for y in np.nonzero(hrun >= min_h)[0]:
        # erase only the long horizontal run pixels, keep text crossing? erase whole run segments
        row = mask[y]
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        for st, en in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if en - st >= min_h:
                clean[y, st:en] = 255
    for x in np.nonzero(vrun >= min_v)[0]:
        col = mask[:, x]
        d = np.diff(np.concatenate(([0], col.astype(np.int8), [0])))
        for st, en in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if en - st >= min_v:
                clean[st:en, x] = 255
    mask = binarize(clean)
    img = clean
    lines = []
    for y0, y1 in segment_lines(mask):
        band = mask[y0:y1]
        xs = np.nonzero(band.any(axis=0))[0]
        if len(xs) == 0:
            continue
        text = ocr_image(img[y0:y1, :])
        lines.append({"bbox": [int(xs.min()), int(y0), int(xs.max()) + 1, int(y1)], "kind": "line",
                      "order": len(lines) + 1, "content": text})
    md = "\n".join(l["content"] for l in lines)
    elapsed = time.perf_counter() - t0
    return DocumentResult(lines, md, {"regions": lines, "markdown": md, "num_regions": len(lines)}, elapsed)


def save_layout_overlay(img, result, out_path: str):
    a = np.asarray(img)
    if a.ndim == 2:
        im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
    else:
        im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(find_font(True), 26)
    regions = result.regions if isinstance(result, DocumentResult) else result
    for r in regions:
        x0, y0, x1, y1 = r["bbox"]
        col = COLORS.get(r["kind"], (120, 120, 120))
        d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], outline=col, width=3)
        label = f"[{r['order']}] {r['kind']}"
        ty = max(0, y0 - 32)
        d.rectangle([x0 - 4, ty, x0 - 4 + d.textlength(label, font=font) + 6, ty + 28], fill=col)
        d.text((x0 - 1, ty), label, font=font, fill=(255, 255, 255))
    im.save(out_path)
    return out_path
