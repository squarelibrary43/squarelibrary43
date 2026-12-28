"""Stage-2 table structure reconstruction from ruling-line pixels."""
from __future__ import annotations

import html as _html
import re
from html.parser import HTMLParser

import numpy as np

from .glyph_ocr import binarize, ocr_image
from .layout import detect_ruling_lines


def _cluster_positions(vals, tol=4):
    vals = sorted(vals)
    groups = []
    for v in vals:
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def extract_grid(mask: np.ndarray):
    hlines, vlines = detect_ruling_lines(mask)
    ys = _cluster_positions([h["yc"] for h in hlines])
    xs = _cluster_positions([v["xc"] for v in vlines])
    return ys, xs, hlines, vlines


def _border_present(mask, horizontal: bool, pos: float, a: float, b: float, thick: int = 4) -> bool:
    """Check whether a ruling segment exists along position pos between a and b."""
    H, W = mask.shape
    a_i = int(round(a)) + 3
    b_i = int(round(b)) - 3
    if b_i <= a_i:
        a_i, b_i = int(round(a)), int(round(b))
    p = int(round(pos))
    if horizontal:
        y0, y1 = max(0, p - thick), min(H, p + thick + 1)
        seg = mask[y0:y1, max(0, a_i):min(W, b_i)]
        if seg.size == 0:
            return False
        cover = seg.any(axis=0).mean()
    else:
        x0, x1 = max(0, p - thick), min(W, p + thick + 1)
        seg = mask[max(0, a_i):min(H, b_i), x0:x1]
        if seg.size == 0:
            return False
        cover = seg.any(axis=1).mean()
    return cover >= 0.6


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def parse_table(img, header_rows: int | None = None) -> dict:
    """Reconstruct table structure and cell text from a cropped table image."""
    mask = binarize(img)
    gray = np.asarray(img)
    ys, xs, _, _ = extract_grid(mask)
    if len(ys) < 2 or len(xs) < 2:
        text = ocr_image(gray)
        return {"html": "<table><tr><td>" + _html.escape(text) + "</td></tr></table>", "cells": [], "rows": 1, "cols": 1}
    nr, nc = len(ys) - 1, len(xs) - 1
    uf = _UF(nr * nc)
    right_missing = np.zeros((nr, nc), bool)
    bottom_missing = np.zeros((nr, nc), bool)
    for r in range(nr):
        for c in range(nc):
            if c + 1 < nc:
                if not _border_present(mask, False, xs[c + 1], ys[r], ys[r + 1]):
                    uf.union(r * nc + c, r * nc + c + 1)
                    right_missing[r, c] = True
            if r + 1 < nr:
                if not _border_present(mask, True, ys[r + 1], xs[c], xs[c + 1]):
                    uf.union(r * nc + c, (r + 1) * nc + c)
                    bottom_missing[r, c] = True
    groups: dict[int, list] = {}
    for r in range(nr):
        for c in range(nc):
            groups.setdefault(uf.find(r * nc + c), []).append((r, c))
    cells = []
    for members in groups.values():
        rs = [m[0] for m in members]
        cs = [m[1] for m in members]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        # interior crop, inset past ruling thickness
        yy0 = int(round(ys[r0])) + 3
        yy1 = int(round(ys[r1 + 1])) - 2
        xx0 = int(round(xs[c0])) + 3
        xx1 = int(round(xs[c1 + 1])) - 2
        crop = gray[max(0, yy0):max(yy0 + 1, yy1), max(0, xx0):max(xx0 + 1, xx1)]
        text = ocr_image(crop, join=" ").strip()
        cells.append({"r": r0, "c": c0, "rowspan": r1 - r0 + 1, "colspan": c1 - c0 + 1, "text": text,
                      "bbox": (xx0, yy0, xx1, yy1)})
    cells.sort(key=lambda c: (c["r"], c["c"]))
    # header detection: bold text has thicker strokes; use first row as header if it is
    # visually bold compared with body, else treat first row as header anyway if all cells
    # in row 0 are non-numeric? Simpler: first row is header when its glyphs are bolder.
    hdr = _first_row_is_header(gray, ys, xs, cells) if header_rows is None else header_rows > 0
    # rows that are entirely header-like: row 0 and any row above the first body row spanned by header rowspans
    header_limit = 0
    if hdr:
        header_limit = 1
        for c in cells:
            if c["r"] == 0:
                header_limit = max(header_limit, c["rowspan"])
        # also rows whose cells are bold
        for rr in range(1, nr):
            row_cells = [c for c in cells if c["r"] == rr]
            if row_cells and all(_cell_bold(gray, c["bbox"]) for c in row_cells):
                header_limit = max(header_limit, rr + 1)
            else:
                break
    for c in cells:
        c["header"] = c["r"] < header_limit
    return {"html": cells_html(cells, nr), "cells": cells, "rows": nr, "cols": nc,
            "ys": ys, "xs": xs}


def _stroke_ratio(crop: np.ndarray) -> float:
    m = binarize(crop)
    if not m.any():
        return 0.0
    # horizontal run lengths average approximates stroke thickness
    runs = []
    for row in m:
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        s = np.nonzero(d == 1)[0]
        e = np.nonzero(d == -1)[0]
        runs.extend((e - s).tolist())
    return float(np.median(runs)) if runs else 0.0


def _cell_bold(gray, bbox) -> bool:
    x0, y0, x1, y1 = bbox
    crop = gray[max(0, y0):y1, max(0, x0):x1]
    return _stroke_ratio(crop) >= 3.5


def _first_row_is_header(gray, ys, xs, cells) -> bool:
    row0 = [c for c in cells if c["r"] == 0]
    if not row0:
        return False
    return all(_cell_bold(gray, c["bbox"]) for c in row0)


def cells_html(cells, nrows) -> str:
    by_row: dict[int, list] = {}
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
            out.append(f"<{tag}{attrs}>{_html.escape(c['text'])}</{tag}>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


# ------------------------------------------------------------------ metrics
class _TableHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cur = None
        self.cell = None
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cur = []
            self.rows.append(self.cur)
        elif tag in ("td", "th"):
            a = dict(attrs)
            self.cell = {"tag": tag, "rowspan": int(a.get("rowspan", 1) or 1),
                         "colspan": int(a.get("colspan", 1) or 1), "text": ""}
            self.buf = []
            if self.cur is None:
                self.cur = []
                self.rows.append(self.cur)
            self.cur.append(self.cell)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = "".join(self.buf).strip()
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.buf.append(data)


def parse_html_table(s: str):
    p = _TableHTMLParser()
    p.feed(s)
    return p.rows


class Node:
    __slots__ = ("tag", "children", "text")

    def __init__(self, tag, text=""):
        self.tag = tag
        self.children: list[Node] = []
        self.text = text

    def size(self):
        return 1 + sum(ch.size() for ch in self.children)


def html_to_tree(s: str, structure_only: bool) -> Node:
    rows = parse_html_table(s)
    root = Node("table")
    for row in rows:
        tr = Node("tr")
        root.children.append(tr)
        for c in row:
            attrs = c["tag"]
            if c["rowspan"] > 1:
                attrs += f"|rs{c['rowspan']}"
            if c["colspan"] > 1:
                attrs += f"|cs{c['colspan']}"
            td = Node(attrs)
            if not structure_only:
                td.children.append(Node("#text", re.sub(r"\s+", " ", c["text"]).strip()))
            tr.children.append(td)
    return root


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[lb]


def _rename_cost(a: Node, b: Node) -> float:
    if a.tag != b.tag:
        return 1.0
    if a.tag == "#text":
        m = max(len(a.text), len(b.text))
        return 0.0 if m == 0 else _lev(a.text, b.text) / m
    return 0.0


def tree_edit_distance(t1: Node, t2: Node) -> float:
    """Zhang-Shasha tree edit distance."""
    def index(root):
        nodes = []
        lmd = []

        def walk(n):
            first = None
            for ch in n.children:
                li = walk(ch)
                if first is None:
                    first = li
            i = len(nodes)
            nodes.append(n)
            lmd.append(first if first is not None else i)
            return lmd[i]
        walk(root)
        return nodes, lmd

    n1, l1 = index(t1)
    n2, l2 = index(t2)

    def keyroots(lmd):
        seen = {}
        for i, l in enumerate(lmd):
            seen[l] = i
        return sorted(seen.values())

    kr1, kr2 = keyroots(l1), keyroots(l2)
    td = np.zeros((len(n1), len(n2)))
    for i in kr1:
        for j in kr2:
            li, lj = l1[i], l2[j]
            m = i - li + 2
            n = j - lj + 2
            fd = np.zeros((m, n))
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + 1
            for y in range(1, n):
                fd[0][y] = fd[0][y - 1] + 1
            for x in range(1, m):
                for y in range(1, n):
                    ni = li + x - 1
                    nj = lj + y - 1
                    if l1[ni] == li and l2[nj] == lj:
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1,
                                       fd[x - 1][y - 1] + _rename_cost(n1[ni], n2[nj]))
                        td[ni][nj] = fd[x][y]
                    else:
                        px = l1[ni] - li
                        py = l2[nj] - lj
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[px][py] + td[ni][nj])
    return float(td[len(n1) - 1][len(n2) - 1])


def teds(pred_html: str, gt_html: str, structure_only: bool = False) -> float:
    t1 = html_to_tree(pred_html or "<table></table>", structure_only)
    t2 = html_to_tree(gt_html or "<table></table>", structure_only)
    d = tree_edit_distance(t1, t2)
    return max(0.0, 1.0 - d / max(t1.size(), t2.size(), 1))


def teds_s(pred_html: str, gt_html: str) -> float:
    return teds(pred_html, gt_html, structure_only=True)


def levenshtein(a: str, b: str) -> int:
    return _lev(a, b)


def ned(pred: str, gt: str) -> float:
    m = max(len(pred), len(gt))
    return 0.0 if m == 0 else _lev(pred, gt) / m
