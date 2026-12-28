"""Pixel-based local OCR: glyph templates rendered from a system TrueType font.

Everything here works on grayscale numpy arrays (0..255, dark ink on light paper).
No network, no model weights, no API keys.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

ASCII = [chr(c) for c in range(33, 127)]
MATH_SYMBOLS = ["\u00d7", "\u00f7", "\u2212", "\u2264", "\u2265"]
CHARSET = ASCII + MATH_SYMBOLS
CANVAS = 64
SIZE_RANGE = list(range(9, 49))


def find_font(bold: bool = False) -> str:
    for p in (BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if os.path.exists(p):
            return p
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("No DejaVu/Liberation TrueType font found")


def to_gray(img) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32)
        a = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return a.astype(np.float32)


def binarize(gray, thresh: float = 128.0) -> np.ndarray:
    return to_gray(gray) < thresh


# ---------------------------------------------------------------- templates
def _canvas(mask: np.ndarray) -> np.ndarray:
    """Crop to ink bbox and place unscaled (centered) on a fixed canvas."""
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    if h > CANVAS or w > CANVAS:
        sc = min(CANVAS / h, CANVAS / w)
        crop = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize(
            (max(1, int(w * sc)), max(1, int(h * sc))), Image.BILINEAR), np.float32) / 255.0
        h, w = crop.shape
    out = np.zeros((CANVAS, CANVAS), np.float32)
    y0, x0 = (CANVAS - h) // 2, (CANVAS - w) // 2
    out[y0:y0 + h, x0:x0 + w] = crop
    return out


@lru_cache(maxsize=1)
def glyph_templates():
    """Templates at native pixel sizes. Each entry: char, size, feature, bottom offset
    of the glyph bottom relative to the text baseline (in px), glyph height."""
    chars, sizes, feats, bots, heights = [], [], [], [], []
    for bold in (False, True):
        path = find_font(bold)
        for size in SIZE_RANGE:
            font = ImageFont.truetype(path, size)
            asc, _ = font.getmetrics()
            base = size + asc
            for ch in CHARSET:
                img = Image.new("L", (size * 3, size * 4), 255)
                ImageDraw.Draw(img).text((size, size), ch, font=font, fill=0)
                m = np.asarray(img) < 128
                if not m.any():
                    continue
                ys, xs = np.nonzero(m)
                v = _canvas(m).ravel()
                v = v - v.mean()
                v /= np.linalg.norm(v) + 1e-8
                chars.append(ch)
                sizes.append(size)
                feats.append(v)
                bots.append((ys.max() + 1 - base) / size)
                heights.append(ys.max() - ys.min() + 1)
    return (chars, np.array(sizes), np.stack(feats).astype(np.float32),
            np.array(bots, np.float32), np.array(heights, np.float32))


def classify_glyph(mask: np.ndarray, size_hint: float | None = None,
                   bottom_rel: float | None = None, size_tol: int = 4):
    """Return (char, score). bottom_rel = (glyph_bottom - baseline) / font_size."""
    chars, sizes, F, bots, heights = glyph_templates()
    v = _canvas(mask).ravel()
    v = v - v.mean()
    v /= np.linalg.norm(v) + 1e-8
    scores = F @ v
    if size_hint is not None:
        ok = np.abs(sizes - size_hint) <= size_tol
        if ok.any():
            scores = np.where(ok, scores, -2.0)
    if bottom_rel is not None:
        scores = scores - 0.25 * np.minimum(np.abs(bots - bottom_rel), 0.6)
    i = int(np.argmax(scores))
    ch = chars[i]
    if ch == "\u2212":
        ch = "-"
    return ch, float(scores[i])


# ---------------------------------------------------------------- components
def connected_components(mask: np.ndarray, connectivity: int = 8):
    """Label binary mask with run-length union-find. Returns list of dicts."""
    mask = np.asarray(mask, bool)
    H, W = mask.shape
    parent: list[int] = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs = []
    prev = []
    pad = 1 if connectivity == 8 else 0
    for y in range(H):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        diff = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0]
        cur = []
        j = 0
        for x0, x1 in zip(starts, ends):
            lab = len(parent)
            parent.append(lab)
            while j < len(prev) and prev[j][1] + pad <= x0:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] - pad < x1:
                union(lab, prev[k][2])
                k += 1
            cur.append((int(x0), int(x1), lab))
            runs.append((y, int(x0), int(x1), lab))
        prev = cur
    comps: dict[int, dict] = {}
    for y, x0, x1, lab in runs:
        r = find(lab)
        c = comps.get(r)
        if c is None:
            comps[r] = {"y0": y, "y1": y + 1, "x0": x0, "x1": x1, "area": x1 - x0, "runs": [(y, x0, x1)]}
        else:
            c["y0"] = min(c["y0"], y)
            c["y1"] = max(c["y1"], y + 1)
            c["x0"] = min(c["x0"], x0)
            c["x1"] = max(c["x1"], x1)
            c["area"] += x1 - x0
            c["runs"].append((y, x0, x1))
    out = []
    for c in comps.values():
        m = np.zeros((c["y1"] - c["y0"], c["x1"] - c["x0"]), bool)
        for y, x0, x1 in c["runs"]:
            m[y - c["y0"], x0 - c["x0"]: x1 - c["x0"]] = True
        c["mask"] = m
        del c["runs"]
        _finish(c)
        out.append(c)
    out.sort(key=lambda c: (c["x0"], c["y0"]))
    return out


def _finish(c):
    c["w"] = c["x1"] - c["x0"]
    c["h"] = c["y1"] - c["y0"]
    c["cx"] = (c["x0"] + c["x1"]) / 2.0
    c["cy"] = (c["y0"] + c["y1"]) / 2.0
    return c


def merge_components(group: list[dict]) -> dict:
    gx0 = min(k["x0"] for k in group)
    gx1 = max(k["x1"] for k in group)
    gy0 = min(k["y0"] for k in group)
    gy1 = max(k["y1"] for k in group)
    m = np.zeros((gy1 - gy0, gx1 - gx0), bool)
    for k in group:
        m[k["y0"] - gy0:k["y1"] - gy0, k["x0"] - gx0:k["x1"] - gx0] |= k["mask"]
    return _finish({"x0": gx0, "x1": gx1, "y0": gy0, "y1": gy1, "mask": m, "area": int(m.sum()),
                    "parts": len(group)})


# ---------------------------------------------------------------- lines
def horizontal_runs(profile_nonzero: np.ndarray, min_gap: int = 1):
    bands = []
    start = None
    gap = 0
    end = 0
    for i, v in enumerate(profile_nonzero):
        if v:
            if start is None:
                start = i
            gap = 0
            end = i + 1
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                bands.append((start, end))
                start = None
    if start is not None:
        bands.append((start, end))
    return bands


def segment_lines(mask: np.ndarray, merge_gap: int | None = None):
    """Split into text line bands via horizontal projection, merging tiny gaps
    (dots of i/j, underscores) into the neighbouring band."""
    bands = horizontal_runs(mask.any(axis=1), 1)
    if not bands:
        return []
    heights = [b - a for a, b in bands]
    ref = float(max(heights))
    mg = merge_gap if merge_gap is not None else max(3, int(round(0.30 * ref)))
    merged = [list(bands[0])]
    for a, b in bands[1:]:
        thin_prev = (merged[-1][1] - merged[-1][0]) <= 0.3 * ref
        thin_cur = (b - a) <= 0.3 * ref
        if a - merged[-1][1] <= mg and (thin_prev or thin_cur):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    # a leading thin band (e.g. dots of j) merged forward may still be thin; fine
    return [(a, b) for a, b in merged]


def estimate_pitch(comps: list[dict]) -> float:
    """Monospace pitch from component centre spacing."""
    if len(comps) < 2:
        hs = [c["h"] for c in comps] or [10]
        return max(4.0, 0.8 * max(hs))
    cs = sorted(c["cx"] for c in comps)
    d = np.diff(cs)
    hs = np.array([c["h"] for c in comps], float)
    tall = hs[hs >= 0.6 * np.percentile(hs, 80)]
    ref_h = float(np.median(tall)) if len(tall) else float(np.median(hs))
    lo = 0.45 * ref_h  # smaller distances are intra-glyph (quotes, dots)
    cand = d[d >= lo]
    if len(cand) == 0:
        return max(4.0, 0.8 * ref_h)
    # pitch ~ smallest cluster of inter-character distances; use lower quartile-ish
    cand = np.sort(cand)
    base = cand[len(cand) // 4] if len(cand) >= 4 else cand[0]
    near = cand[(cand >= base * 0.8) & (cand <= base * 1.25)]
    pitch = float(np.median(near)) if len(near) else float(base)
    # guard: fragments (e.g. '%') can make the spacing estimate collapse.
    # monospace pitch is about 0.8 x cap height.
    tall_h = float(np.percentile(hs, 90))
    if pitch < 0.62 * tall_h:
        return 0.80 * tall_h
    return pitch


def split_touching(comps: list[dict], pitch: float) -> list[dict]:
    """Split components that contain two touching characters (e.g. 'VW', 'vw')."""
    out = []
    for c in comps:
        n = int(round(c["w"] / pitch))
        if c["w"] > 1.35 * pitch and n >= 2 and c["h"] > 0.3 * pitch:
            proj = c["mask"].sum(axis=0).astype(float)
            cuts = []
            for k in range(1, n):
                centre = int(round(k * c["w"] / n))
                lo = max(1, centre - int(0.25 * pitch))
                hi = min(c["w"] - 1, centre + int(0.25 * pitch) + 1)
                if hi <= lo:
                    continue
                seg = proj[lo:hi]
                j = lo + int(np.argmin(seg))
                if proj[j] <= 0.6 * proj.max() and (not cuts or j - cuts[-1] > 0.5 * pitch):
                    cuts.append(j)
            bounds = [0] + cuts + [c["w"]]
            if len(bounds) > 2:
                for a, b in zip(bounds[:-1], bounds[1:]):
                    sub = c["mask"][:, a:b]
                    ys, xs = np.nonzero(sub)
                    if len(ys) == 0:
                        continue
                    nc = {"x0": c["x0"] + a + int(xs.min()), "x1": c["x0"] + a + int(xs.max()) + 1,
                          "y0": c["y0"] + int(ys.min()), "y1": c["y0"] + int(ys.max()) + 1}
                    nc["mask"] = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
                    nc["area"] = int(nc["mask"].sum())
                    out.append(_finish(nc))
                continue
        out.append(c)
    return out


def group_glyphs(comps: list[dict], pitch: float) -> list[dict]:
    """Merge components that belong to the same character cell (i-dots, quotes, '=')."""
    comps = sorted(comps, key=lambda c: c["cx"])
    groups: list[list[dict]] = []
    for c in comps:
        placed = False
        for g in groups[-3:]:
            gcx = float(np.mean([k["cx"] for k in g]))
            gx0 = min(k["x0"] for k in g)
            gx1 = max(k["x1"] for k in g)
            ov = min(gx1, c["x1"]) - max(gx0, c["x0"])
            gy0 = min(k["y0"] for k in g)
            gy1 = max(k["y1"] for k in g)
            vgap = max(gy0, c["y0"]) - min(gy1, c["y1"])
            near_v = vgap <= max(6, 0.8 * max(c["h"], gy1 - gy0))
            if near_v and (abs(c["cx"] - gcx) < 0.58 * pitch or ov > 0.5 * min(c["w"], gx1 - gx0)):
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])
    out = [merge_components(g) for g in groups]
    out.sort(key=lambda c: c["x0"])
    return out


def estimate_baseline(glyphs: list[dict]) -> float:
    bots = np.array([g["y1"] for g in glyphs], float)
    hs = np.array([g["h"] for g in glyphs], float)
    tall = bots[hs >= 0.55 * np.percentile(hs, 85)]
    if len(tall) == 0:
        tall = bots
    vals, counts = np.unique(np.round(tall), return_counts=True)
    # modal bottom, tie -> larger (baseline below x-height tops)
    best = vals[np.argmax(counts + 0.01 * np.arange(len(vals)) / max(1, len(vals)))]
    return float(best)


def recognize_line(mask: np.ndarray, y0: int, y1: int, x0: int | None = None, x1: int | None = None,
                   comps=None) -> str:
    W = mask.shape[1]
    x0 = 0 if x0 is None else x0
    x1 = W if x1 is None else x1
    if comps is None:
        comps = connected_components(mask[y0:y1, x0:x1])
        for c in comps:
            c["x0"] += x0; c["x1"] += x0; c["cx"] += x0
            c["y0"] += y0; c["y1"] += y0; c["cy"] += y0
    comps = [c for c in comps if c["x1"] > x0 and c["x0"] < x1 and c["y1"] > y0 and c["y0"] < y1]
    if not comps:
        return ""
    pitch = estimate_pitch(comps)
    comps = split_touching(comps, pitch)
    glyphs = group_glyphs(comps, pitch)
    baseline = estimate_baseline(glyphs)
    size_hint = pitch / 0.6025 if pitch and len(glyphs) >= 2 else None
    if size_hint is None:
        hs = np.array([g["h"] for g in glyphs], float)
        size_hint = float(hs.max()) / 0.75
    chars = []
    for g in glyphs:
        rel = None
        if size_hint:
            rel = (g["y1"] - baseline) / size_hint
        ch, sc = classify_glyph(g["mask"], size_hint=size_hint, bottom_rel=rel, size_tol=5)
        chars.append(ch)
    out = [chars[0]]
    for i in range(len(glyphs) - 1):
        d = glyphs[i + 1]["cx"] - glyphs[i]["cx"]
        n = int(round(d / pitch)) - 1 if pitch > 0 else 0
        if d > 1.6 * pitch and n >= 1:
            out.append(" " * n)
        out.append(chars[i + 1])
    return "".join(out)


def ocr_image(img, join: str = "\n") -> str:
    """OCR a crop containing one or more text lines (no 2D layout analysis)."""
    mask = binarize(img)
    lines = []
    for y0, y1 in segment_lines(mask):
        t = recognize_line(mask, y0, y1)
        if t:
            lines.append(t)
    return join.join(lines)
