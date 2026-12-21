"""Mini-SoloSpec: Zero-dependency local recreation of NVIDIA SoloSpec (arXiv:2612.23239)."""

from .model import (
    CORPUS_SEQUENCES,
    EVAL_PROMPTS,
    FrozenARTransformer,
    LoRAAdapter,
    SimpleTokenizer,
    build_pretrained_base,
)
from .trainer import TrainMetrics, train_solospec_lora
from .decoder import DecodeResult, DecodeStep, decode_ar, decode_solospec

__all__ = [
    "CORPUS_SEQUENCES",
    "EVAL_PROMPTS",
    "SimpleTokenizer",
    "FrozenARTransformer",
    "LoRAAdapter",
    "build_pretrained_base",
    "TrainMetrics",
    "train_solospec_lora",
    "DecodeResult",
    "DecodeStep",
    "decode_ar",
    "decode_solospec",
]
