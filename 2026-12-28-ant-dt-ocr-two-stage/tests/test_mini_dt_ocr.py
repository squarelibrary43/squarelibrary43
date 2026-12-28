import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "tests" else HERE
sys.path.insert(0, ROOT)

from mini_dt_ocr import synthetic_docs as S
from mini_dt_ocr.glyph_ocr import ocr_image, find_font
from mini_dt_ocr.layout import analyze_layout
from mini_dt_ocr.table_parser import parse_table, teds, teds_s, ned
from mini_dt_ocr.formula_parser import parse_formula, formula_similarity
from mini_dt_ocr.pipeline import parse_document, naive_parse_document, recognize_region


def render(text, size=26, bold=False):
    font = ImageFont.truetype(find_font(bold), size)
    im = Image.new("L", (int(len(text) * size) + 80, size * 3), 255)
    ImageDraw.Draw(im).text((20, 20), text, font=font, fill=0)
    return np.asarray(im)


class TestMiniDTOCR(unittest.TestCase):
    def test_glyph_ocr_accuracy(self):
        for text in ["Hello World 123", "Revenue 2026: 1,250.75 (USD)", "The quick brown fox jumps over the lazy dog."]:
            self.assertEqual(ocr_image(render(text)), text)

    def test_glyph_ocr_bold_title(self):
        self.assertEqual(ocr_image(render("Quarterly Financial Summary", 40, True)), "Quarterly Financial Summary")

    def test_two_column_reading_order(self):
        doc = S.doc_two_column_paper()
        regs = analyze_layout(doc["image"])
        self.assertEqual([r["kind"] for r in regs], ["title", "text", "text", "text", "text", "formula"])
        res = parse_document(doc["image"])
        contents = [r["content"] for r in res.regions]
        self.assertTrue(contents[1].startswith("Abstract"))
        self.assertTrue(contents[2].startswith("Results"))
        self.assertTrue(contents[3].startswith("Method"))
        self.assertTrue(contents[4].startswith("We evaluate"))
        self.assertEqual([r["order"] for r in res.regions], [1, 2, 3, 4, 5, 6])

    def test_layout_kinds_all_docs(self):
        for doc in S.all_documents():
            regs = analyze_layout(doc["image"])
            self.assertEqual([r["kind"] for r in regs], [r["kind"] for r in doc["regions"]], doc["name"])

    def _table(self, doc):
        regs = analyze_layout(doc["image"])
        x0, y0, x1, y1 = [r for r in regs if r["kind"] == "table"][0]["bbox"]
        crop = doc["image"][max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4]
        return parse_table(crop)["html"]

    def test_rowspan_colspan_financial(self):
        doc = S.doc_financial_merged_table()
        html = self._table(doc)
        gt = [r for r in doc["regions"] if r["kind"] == "table"][0]["html"]
        self.assertIn('colspan="4"', html)
        self.assertIn('rowspan="2"', html)
        self.assertEqual(html, gt)

    def test_rowspan_delivery_slip(self):
        doc = S.doc_delivery_slip_rowspan()
        html = self._table(doc)
        self.assertEqual(html.count('rowspan="3"'), 2)
        self.assertIn("Alpha Mart", html)
        self.assertIn("Beta Foods", html)

    def test_mixed_header_spans(self):
        doc = S.doc_mixed_table_and_columns()
        html = self._table(doc)
        gt = [r for r in doc["regions"] if r["kind"] == "table"][0]["html"]
        self.assertIn('colspan="2"', html)
        self.assertEqual(teds_s(html, gt), 1.0)
        self.assertEqual(teds(html, gt), 1.0)

    def test_fraction_latex(self):
        img = S.render_formula_crop(S.F1, 32)
        out = parse_formula(img)
        self.assertEqual(out.replace(" ", ""), "\\frac{a+b}{c}")
        self.assertGreaterEqual(formula_similarity(out, S.F1_TEX), 0.99)

    def test_superscript_subscript_latex(self):
        doc = S.doc_math_formula_sheet()
        res = parse_document(doc["image"])
        formulas = [r["content"] for r in res.regions if r["kind"] == "formula"]
        self.assertEqual(formulas[1], "x^{2} + y^{2} = z^{2}")
        self.assertEqual(formulas[2], "a_{1} + a_{2} = S")

    def test_metrics_teds_and_ned(self):
        a = "<table><tr><td>A</td><td>B</td></tr></table>"
        self.assertEqual(teds(a, a), 1.0)
        self.assertEqual(teds_s(a, a), 1.0)
        b = "<table><tr><td>A</td></tr><tr><td>B</td></tr></table>"
        self.assertLess(teds_s(b, a), 1.0)
        c = "<table><tr><td>X</td><td>B</td></tr></table>"
        self.assertEqual(teds_s(c, a), 1.0)
        self.assertLess(teds(c, a), 1.0)
        self.assertEqual(ned("abc", "abc"), 0.0)
        self.assertAlmostEqual(ned("abc", "abd"), 1 / 3)

    def test_region_mode(self):
        crops = {c["name"]: c for c in S.region_crops()}
        gt = [r for r in S.doc_financial_merged_table()["regions"] if r["kind"] == "table"][0]["html"]
        self.assertEqual(recognize_region(crops["region_table"]["image"], "table"), gt)
        self.assertGreaterEqual(formula_similarity(recognize_region(crops["region_formula"]["image"], "formula"), S.F1_TEX), 0.99)
        self.assertEqual(recognize_region(crops["region_text"]["image"], "text"), crops["region_text"]["text"])

    def test_end_to_end_markdown_json(self):
        doc = S.doc_mixed_table_and_columns()
        res = parse_document(doc["image"])
        self.assertTrue(res.markdown.startswith("# Warehouse Throughput Report"))
        self.assertIn("<table>", res.markdown)
        self.assertIn("Analysis Left", res.markdown)
        self.assertEqual(res.json["num_regions"], 4)
        self.assertIn("regions", res.json)
        self.assertGreater(res.timing, 0)
        doc2 = S.doc_math_formula_sheet()
        md = parse_document(doc2["image"]).markdown
        self.assertIn("$$", md)
        self.assertIn("^{2}", md)

    def test_naive_loses_columns_and_spans(self):
        doc = S.doc_two_column_paper()
        nv = naive_parse_document(doc["image"])
        # a flat scan puts the right-column heading on the same line as the left-column heading
        self.assertTrue(any("Abstract" in ln and "Method" in ln for ln in nv.markdown.splitlines()))
        d2 = S.doc_delivery_slip_rowspan()
        nv2 = naive_parse_document(d2["image"])
        self.assertNotIn("rowspan", nv2.markdown)

    def test_determinism(self):
        doc = S.doc_financial_merged_table()
        a = parse_document(doc["image"])
        b = parse_document(doc["image"])
        self.assertEqual(a.markdown, b.markdown)
        self.assertEqual(a.regions, b.regions)


if __name__ == "__main__":
    unittest.main()
