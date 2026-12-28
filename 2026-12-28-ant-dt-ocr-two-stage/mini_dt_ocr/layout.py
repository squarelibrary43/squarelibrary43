"""Stage-1 PP-DocLayoutV4-style pixel layout analyzer.

Detects ruled tables from long horizontal/vertical dark runs, masks them, then
splits the remaining ink with a recursive XY-Cut on projection profiles, classifies
blocks (title / text / formula) and orders them in multi-column reading order.
"""
from __future__ import annotations

import numpy as np

from .glyph_ocr import binarize, connected_components, segment_lines


def _runs_1d(flags: np.ndarray):
    out = []
    start = None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def _long_run_mask_rows(mask: np.ndarray, min_len: int) -> np.ndarray:
    """For each row, True if it contains a horizontal dark run >= min_len."""
    H, W = mask.shape
    res = np.zeros(H, bool)
    for y in range(H):
        row = mask[y]
        if row.sum() < min_len:
            continue
        # longest run via cumulative trick
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        s = np.nonzero(d == 1)[0]
        e = np.nonzero(d == -1)[0]
        if len(s) and (e - s).max() >= min_len:
            res[y] = True
    return res


def detect_ruling_lines(mask: np.ndarray):
    H, W = mask.shape
    min_h = max(60, int(0.12 * W))
    min_v = max(40, int(0.04 * H))
    hrows = _long_run_mask_rows(mask, min_h)
    vcols = _long_run_mask_rows(mask.T, min_v)
    hlines = []
    for a, b in _runs_1d(hrows):
        band = mask[a:b]
        cols = np.nonzero(band.any(axis=0))[0]
        # restrict to long-run extent
        hlines.append({"y0": a, "y1": b, "yc": (a + b - 1) / 2.0})
    vlines = []
    for a, b in _runs_1d(vcols):
        vlines.append({"x0": a, "x1": b, "xc": (a + b - 1) / 2.0})
    # compute extents
    for h in hlines:
        band = mask[h["y0"]:h["y1"]]
        # columns covered by long runs
        cover = np.zeros(W, bool)
        for y in range(h["y0"], h["y1"]):
            row = mask[y]
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            s = np.nonzero(d == 1)[0]
            e = np.nonzero(d == -1)[0]
            for ss, ee in zip(s, e):
                if ee - ss >= min_h:
                    cover[ss:ee] = True
        xs = np.nonzero(cover)[0]
        h["x0"], h["x1"] = int(xs.min()), int(xs.max()) + 1
    for v in vlines:
        band = mask[:, v["x0"]:v["x1"]]
        cover = np.zeros(H, bool)
        for x in range(v["x0"], v["x1"]):
            col = mask[:, x]
            d = np.diff(np.concatenate(([0], col.astype(np.int8), [0])))
            s = np.nonzero(d == 1)[0]
            e = np.nonzero(d == -1)[0]
            for ss, ee in zip(s, e):
                if ee - ss >= min_v:
                    cover[ss:ee] = True
        ys = np.nonzero(cover)[0]
        v["y0"], v["y1"] = int(ys.min()), int(ys.max()) + 1
    return hlines, vlines


def detect_tables(mask: np.ndarray):
    """Return list of table bboxes (x0, y0, x1, y1) from intersecting ruling lines."""
    hlines, vlines = detect_ruling_lines(mask)
    if len(hlines) < 2 or len(vlines) < 2:
        return []
    # union-find over lines that intersect
    n = len(hlines) + len(vlines)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tol = 4
    for i, h in enumerate(hlines):
        for j, v in enumerate(vlines):
            if (h["x0"] - tol <= v["xc"] <= h["x1"] + tol) and (v["y0"] - tol <= h["yc"] <= v["y1"] + tol):
                ra, rb = find(i), find(len(hlines) + j)
                if ra != rb:
                    parent[rb] = ra
    groups: dict[int, dict] = {}
    for i, h in enumerate(hlines):
        g = groups.setdefault(find(i), {"h": [], "v": []})
        g["h"].append(h)
    for j, v in enumerate(vlines):
        g = groups.setdefault(find(len(hlines) + j), {"h": [], "v": []})
        g["v"].append(v)
    boxes = []
    for g in groups.values():
        if len(g["h"]) >= 2 and len(g["v"]) >= 2:
            x0 = min(min(h["x0"] for h in g["h"]), min(v["x0"] for v in g["v"]))
            x1 = max(max(h["x1"] for h in g["h"]), max(v["x1"] for v in g["v"]))
            y0 = min(min(h["y0"] for h in g["h"]), min(v["y0"] for v in g["v"]))
            y1 = max(max(h["y1"] for h in g["h"]), max(v["y1"] for v in g["v"]))
            boxes.append((int(x0), int(y0), int(x1), int(y1)))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


# ------------------------------------------------------------------ XY-cut
def _projection_gaps(profile: np.ndarray, min_gap: int):
    """Return content segments separated by zero-runs >= min_gap."""
    nz = profile > 0
    segs = []
    start = None
    gap_start = None
    for i, v in enumerate(nz):
        if v:
            if start is None:
                start = i
            gap_start = None
            end = i + 1
        else:
            if start is not None:
                if gap_start is None:
                    gap_start = i
                if i - gap_start + 1 >= min_gap:
                    segs.append((start, end))
                    start = None
    if start is not None:
        segs.append((start, end))
    return segs


def xy_cut(mask: np.ndarray, box, h_gap: int, v_gap: int, depth: int = 0):
    """Recursive XY-cut. Returns leaves in reading order (list of boxes)."""
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1]
    ys = np.nonzero(sub.any(axis=1))[0]
    xs = np.nonzero(sub.any(axis=0))[0]
    if len(ys) == 0:
        return []
    # tighten
    tx0, tx1 = x0 + int(xs.min()), x0 + int(xs.max()) + 1
    ty0, ty1 = y0 + int(ys.min()), y0 + int(ys.max()) + 1
    sub = mask[ty0:ty1, tx0:tx1]
    if depth > 40:
        return [(tx0, ty0, tx1, ty1)]
    row_segs = _projection_gaps(sub.sum(axis=1), h_gap)
    if len(row_segs) > 1:
        leaves = []
        for a, b in row_segs:
            leaves.extend(xy_cut(mask, (tx0, ty0 + a, tx1, ty0 + b), h_gap, v_gap, depth + 1))
        return leaves
    col_segs = _projection_gaps(sub.sum(axis=0), v_gap)
    if len(col_segs) > 1:
        leaves = []
        for a, b in col_segs:
            leaves.extend(xy_cut(mask, (tx0 + a, ty0, tx0 + b, ty1), h_gap, v_gap, depth + 1))
        return leaves
    return [(tx0, ty0, tx1, ty1)]


def _line_heights(mask, box):
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1]
    hs = []
    for a, b in segment_lines(sub):
        band = sub[a:b]
        yy = np.nonzero(band.any(axis=1))[0]
        hs.append(b - a)
    return hs


def _has_fraction_bar(mask, box) -> bool:
    x0, y0, x1, y1 = box
    comps = connected_components(mask[y0:y1, x0:x1])
    for c in comps:
        if c["w"] >= 3 * max(1, c["h"]) and c["w"] >= 20:
            above = [k for k in comps if k is not c and k["y1"] <= c["y0"] + 1 and min(k["x1"], c["x1"]) - max(k["x0"], c["x0"]) > 0]
            below = [k for k in comps if k is not c and k["y0"] >= c["y1"] - 1 and min(k["x1"], c["x1"]) - max(k["x0"], c["x0"]) > 0]
            if above and below:
                return True
    return False


def analyze_layout(img) -> list[dict]:
    """Return regions [{bbox, kind, order}] in reading order."""
    gray = np.asarray(img)
    mask = binarize(gray)
    H, W = mask.shape
    tables = detect_tables(mask)
    work = mask.copy()
    for (x0, y0, x1, y1) in tables:
        work[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = False
    # estimate text line height
    line_bands = segment_lines(work) if work.any() else []
    lhs = [b - a for a, b in line_bands]
    lh = float(np.median(lhs)) if lhs else 20.0
    h_gap = max(6, int(round(1.15 * lh)))
    v_gap = max(20, int(round(2.2 * lh)))
    leaves = xy_cut(work, (0, 0, W, H), h_gap, v_gap)
    regions = []
    for b in tables:
        regions.append({"bbox": tuple(b), "kind": "table"})
    for b in leaves:
        regions.append({"bbox": tuple(int(v) for v in b), "kind": "text"})
    # classify text leaves
    for r in regions:
        if r["kind"] == "text":
            hs = _line_heights(mask, r["bbox"])
            r["_lh"] = float(np.median(hs)) if hs else 0.0
    body_lh = lh
    for r in regions:
        if r["kind"] != "text":
            continue
        x0, y0, x1, y1 = r["bbox"]
        if _has_fraction_bar(mask, r["bbox"]):
            r["kind"] = "formula"
            continue
        if _looks_like_script_formula(mask, r["bbox"]):
            r["kind"] = "formula"
            continue
        if r["_lh"] >= 1.25 * body_lh and y0 < 0.25 * H:
            r["kind"] = "title"
    for r in regions:
        r.pop("_lh", None)
    regions = order_regions(regions, W)
    for i, r in enumerate(regions):
        r["order"] = i + 1
    return regions


def _looks_like_script_formula(mask, box) -> bool:
    """Display formula with super/subscripts: a smaller component placed to the right
    of a base glyph on the same line, raised (superscript) or lowered (subscript).
    Small components that share their x-range with another component (dots of i/j,
    colon, semicolon) are parts of one glyph and ignored."""
    x0, y0, x1, y1 = box
    if (x1 - x0) >= 0.6 * mask.shape[1]:
        return False
    comps = connected_components(mask[y0:y1, x0:x1])
    if len(comps) < 2:
        return False
    hs = np.array([c["h"] for c in comps], float)
    main_h = float(np.percentile(hs, 90))

    def x_overlap(a, b):
        return min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])

    for c in comps:
        if c["h"] > 0.9 * main_h or c["h"] < 2:
            continue
        if any(k is not c and x_overlap(k, c) > 0.5 * c["w"] for k in comps):
            continue
        left = [k for k in comps if k is not c and k["x1"] <= c["x0"] + 1 and k["h"] >= 0.7 * main_h
                and min(k["y1"], c["y1"]) - max(k["y0"], c["y0"]) > 0]
        if not left:
            continue
        b = max(left, key=lambda k: k["x1"])
        if c["x0"] - b["x1"] > 1.0 * main_h:
            continue
        bh = b["y1"] - b["y0"]
        if c["y1"] <= b["y0"] + 0.5 * bh and c["y0"] < b["y0"]:
            return True
        if c["y0"] >= b["y0"] + 0.5 * bh and c["y1"] > b["y1"] + 0.1 * bh:
            return True
    return False


def order_regions(regions: list[dict], page_w: int) -> list[dict]:
    """Column-aware reading order.
    1. Split into horizontal bands (top-to-bottom).
    2. Within a band, split into columns left-to-right.
    3. Consecutive multi-column bands whose column boundaries align are merged so
       that each column is read top-to-bottom before moving to the next column.
    Full-width elements (titles, tables, display formulas) form single-column bands
    and separate column groups."""
    if not regions:
        return []

    def bands_of(items):
        items_y = sorted(items, key=lambda r: r["bbox"][1])
        groups = [[items_y[0]]]
        cur_bottom = items_y[0]["bbox"][3]
        for r in items_y[1:]:
            if r["bbox"][1] >= cur_bottom - 2:
                groups.append([r])
            else:
                groups[-1].append(r)
            cur_bottom = max(cur_bottom, r["bbox"][3])
        return groups

    def columns_of(items):
        items_x = sorted(items, key=lambda r: r["bbox"][0])
        groups = [[items_x[0]]]
        cur_right = items_x[0]["bbox"][2]
        for r in items_x[1:]:
            if r["bbox"][0] >= cur_right - 2:
                groups.append([r])
            else:
                groups[-1].append(r)
            cur_right = max(cur_right, r["bbox"][2])
        return groups

    def col_span(col):
        return min(r["bbox"][0] for r in col), max(r["bbox"][2] for r in col)

    def aligned(cols_a, cols_b):
        if len(cols_a) != len(cols_b) or len(cols_a) < 2:
            return False
        for a, b in zip(cols_a, cols_b):
            ax0, ax1 = col_span(a)
            bx0, bx1 = col_span(b)
            if min(ax1, bx1) - max(ax0, bx0) <= 0:
                return False
        return True

    bands = bands_of(regions)
    band_cols = [columns_of(b) for b in bands]
    out = []
    i = 0
    while i < len(bands):
        if len(band_cols[i]) >= 2:
            j = i
            while j + 1 < len(bands) and aligned(band_cols[j], band_cols[j + 1]):
                j += 1
            ncol = len(band_cols[i])
            for c in range(ncol):
                col_items = []
                for k in range(i, j + 1):
                    col_items.extend(band_cols[k][c])
                out.extend(sorted(col_items, key=lambda r: (r["bbox"][1], r["bbox"][0])))
            i = j + 1
        else:
            out.extend(sorted(bands[i], key=lambda r: (r["bbox"][1], r["bbox"][0])))
            i += 1
    return out
