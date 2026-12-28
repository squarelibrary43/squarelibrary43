"""Stage-2 2D math layout -> LaTeX parser based on connected components."""
from __future__ import annotations

import numpy as np

from .glyph_ocr import (binarize, classify_glyph, connected_components, estimate_pitch,
                        group_glyphs, split_touching)


def _glyphs(mask: np.ndarray):
    comps = connected_components(mask)
    if not comps:
        return []
    pitch = estimate_pitch(comps)
    comps = split_touching(comps, pitch)
    glyphs = group_glyphs(comps, pitch)
    return glyphs


def _is_bar(g, glyphs) -> bool:
    if g["h"] > max(4, 0.25 * g["w"]) or g["w"] < 12:
        return False
    if g["w"] < 2.5 * g["h"]:
        return False
    above = [k for k in glyphs if k is not g and k["y1"] <= g["y0"] + 1
             and min(k["x1"], g["x1"]) - max(k["x0"], g["x0"]) > 0.3 * min(k["w"], g["w"])]
    below = [k for k in glyphs if k is not g and k["y0"] >= g["y1"] - 1
             and min(k["x1"], g["x1"]) - max(k["x0"], g["x0"]) > 0.3 * min(k["w"], g["w"])]
    if not above or not below:
        return False
    # equals sign: two bars stacked with nothing else; fraction bar is longer than the stacked partner
    return True


def _crop_glyphs(glyphs, x0, y0, x1, y1):
    out = []
    for g in glyphs:
        cx = g["cx"]
        cy = g["cy"]
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            out.append(g)
    return out


def _recognize(g, size_hint, baseline):
    rel = None
    if size_hint:
        rel = (g["y1"] - baseline) / size_hint
    ch, _ = classify_glyph(g["mask"], size_hint=size_hint, bottom_rel=rel, size_tol=8)
    return ch


def _parse_sequence(glyphs) -> str:
    if not glyphs:
        return ""
    glyphs = sorted(glyphs, key=lambda g: g["cx"])
    hs = np.array([g["h"] for g in glyphs], float)
    main_h = float(np.percentile(hs, 80))
    big = [g for g in glyphs if g["h"] >= 0.7 * main_h]
    if not big:
        big = glyphs
    baseline = float(np.median([g["y1"] for g in big]))
    top = float(np.median([g["y0"] for g in big]))
    size_hint = main_h / 0.72

    items = []  # (kind, glyph) kind in base/sup/sub
    for g in glyphs:
        kind = "base"
        if g["h"] <= 0.9 * main_h:
            bh = baseline - top
            if g["y1"] <= top + 0.55 * bh and g["y0"] < top + 0.15 * bh + 1:
                kind = "sup"
            elif g["y0"] >= top + 0.45 * bh and g["y1"] > baseline + 0.08 * bh:
                kind = "sub"
        items.append([kind, g])

    # pitch for spaces
    centers = [g["cx"] for g in glyphs if True]
    pitch = estimate_pitch(glyphs) if len(glyphs) > 1 else main_h

    out = []
    i = 0
    prev_base_cx = None
    while i < len(items):
        kind, g = items[i]
        if kind == "base":
            if prev_base_cx is not None:
                d = g["cx"] - prev_base_cx
                if d > 1.6 * pitch:
                    out.append(" ")
            ch = _recognize(g, size_hint, baseline)
            out.append(ch)
            prev_base_cx = g["cx"]
            # collect following scripts attached to this base: scripts whose left is near this base
            j = i + 1
            sups, subs = [], []
            while j < len(items) and items[j][0] != "base":
                if items[j][0] == "sup":
                    sups.append(items[j][1])
                else:
                    subs.append(items[j][1])
                j += 1
            # scripts may also appear before? handled below
            if sups:
                out.append("^{" + "".join(_recognize(s, size_hint * 0.66, s["y1"]) for s in sups) + "}")
            if subs:
                out.append("_{" + "".join(_recognize(s, size_hint * 0.66, baseline) for s in subs) + "}")
            i = j
        else:
            # script before any base: emit as script anyway
            ch = _recognize(g, size_hint * 0.66, baseline)
            out.append(("^{" if kind == "sup" else "_{") + ch + "}")
            i += 1
    s = "".join(out)
    # tidy spaces around operators
    return s.strip()


def _parse(glyphs) -> str:
    if not glyphs:
        return ""
    bars = [g for g in glyphs if _is_bar(g, glyphs)]
    if bars:
        bar = max(bars, key=lambda g: g["w"])
        num = [g for g in glyphs if g is not bar and g["cy"] < bar["y0"]
               and min(g["x1"], bar["x1"] + 2) - max(g["x0"], bar["x0"] - 2) > 0]
        den = [g for g in glyphs if g is not bar and g["cy"] > bar["y1"]
               and min(g["x1"], bar["x1"] + 2) - max(g["x0"], bar["x0"] - 2) > 0]
        used = set(id(g) for g in num + den + [bar])
        left = [g for g in glyphs if id(g) not in used and g["cx"] < bar["x0"]]
        right = [g for g in glyphs if id(g) not in used and g["cx"] > bar["x1"]]
        parts = []
        if left:
            parts.append(_parse(left))
        parts.append("\\frac{" + _parse(num) + "}{" + _parse(den) + "}")
        if right:
            parts.append(_parse(right))
        return " ".join(p for p in parts if p)
    return _parse_sequence(glyphs)


def parse_formula(img) -> str:
    mask = binarize(img)
    glyphs = _glyphs(mask)
    return _parse(glyphs)


def formula_similarity(pred: str, gt: str) -> float:
    """Token/structure similarity: 1 - NED on whitespace-normalized LaTeX."""
    import re
    from .table_parser import levenshtein
    a = re.sub(r"\s+", "", pred or "")
    b = re.sub(r"\s+", "", gt or "")
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - levenshtein(a, b) / m
