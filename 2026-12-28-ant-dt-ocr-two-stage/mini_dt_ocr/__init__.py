"""Mini-DT-OCR: free, zero-API-key local recreation of the DT-OCR-1.0 two-stage pipeline."""
from .pipeline import parse_document, recognize_region, naive_parse_document, save_layout_overlay, DocumentResult

__all__ = ["parse_document", "recognize_region", "naive_parse_document", "save_layout_overlay", "DocumentResult"]
__version__ = "0.1.0"
