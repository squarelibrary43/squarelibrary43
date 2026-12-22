"""Mini-Loch-Ericht: Zero-Training, Hand-Compiled Byte-Level Transformer (Pure NumPy)."""

from .transformer import DecoderOnlyTransformer, TransformerLayer, AttentionHead
from .compiler import (
    VOCAB_SIZE,
    BOS_TOKEN,
    SIL_DONE_TOKEN,
    EOS_TOKEN,
    sil_token_id,
    is_sil_digit_token,
    encode_bytes,
    decode_visible,
    compile_mini_loch_ericht,
)

__all__ = [
    "DecoderOnlyTransformer",
    "TransformerLayer",
    "AttentionHead",
    "VOCAB_SIZE",
    "BOS_TOKEN",
    "SIL_DONE_TOKEN",
    "EOS_TOKEN",
    "sil_token_id",
    "is_sil_digit_token",
    "encode_bytes",
    "decode_visible",
    "compile_mini_loch_ericht",
]
