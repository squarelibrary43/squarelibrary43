"""Analytic weight compiler for Mini-Loch-Ericht (ZERO training, ZERO gradients).

Compiles every sparse float32 weight matrix directly from first principles:
- Layer 0: Position-free counting via BOS attention + exact ReLU spline (t, t^2)
- Layer 1: Exact lag-shift heads (d=1..5) + arithmetic delimiter & text router heads
- Layer 2: Multi-order suffix-copy induction heads (orders 1..5, with BOS no-match fallback)
           + arithmetic operand-fetch & reverse-readout heads
- Layer 3a: Arithmetic range gating + IEEE-754 float32 wash-out erasure (±2^124)
- Layer 3b: Operand B range gating
- Layer 3c: Silent-token adder FFN + reverse-readout FFN + hand-set English prior price table

No PyTorch, no autograd, no optimizer, no corpus n-gram counting.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .transformer import AttentionHead, DecoderOnlyTransformer, FFNBlock, TransformerLayer

# Vocabulary layout (280 tokens total)
VOCAB_SIZE = 280
BOS_TOKEN = 256
SIL_BASE = 257  # 257..266: digit 0..9 carry 0; 267..276: digit 0..9 carry 1
SIL_DONE_TOKEN = 277
EOS_TOKEN = 278

MAX_POS = 511  # Exact BOS-derived position counter range: t in [0, 511]


def sil_token_id(digit: int, carry: int) -> int:
    assert 0 <= digit <= 9 and carry in (0, 1)
    return SIL_BASE + carry * 10 + digit


def is_sil_digit_token(tok: int) -> bool:
    return SIL_BASE <= tok < SIL_BASE + 20


def encode_bytes(text: str) -> List[int]:
    return [BOS_TOKEN] + list(text.encode("utf-8"))


def decode_visible(tokens: List[int]) -> str:
    raw = bytes(t for t in tokens if 0 <= t < 256)
    return raw.decode("utf-8", errors="replace")


# Residual stream channel layout (d_model = 640)
D_MODEL = 640

C_ONEHOT_START = 0       # 0..255: current byte one-hot
C_BITS_LAG0 = 256        # 256..263: current byte 8-bit bipolar (±1)
C_BITS_LAG1 = 264        # 264..271: x_{t-1}
C_BITS_LAG2 = 272        # 272..279: x_{t-2}
C_BITS_LAG3 = 280        # 280..287: x_{t-3}
C_BITS_LAG4 = 288        # 288..295: x_{t-4}
C_BITS_LAG5 = 296        # 296..303: x_{t-5}

C_CONST_1 = 304
C_IS_BOS = 305
C_INV_POS = 306
C_POS_T = 307
C_POS_T2 = 308
C_IS_DIGIT = 309
C_DIGIT_VAL = 310
C_IS_PLUS = 311
C_IS_EQ = 312
C_IS_SIL_DIGIT = 313
C_SIL_DIGIT_VAL = 314
C_SIL_CARRY_IN = 315
C_IS_SIL_DONE = 316
C_IS_NON_ARITH = 317

# Layer 1 outputs
C_HAS_PLUS = 318
C_P_PLUS = 319
C_HAS_EQ = 320
C_P_EQ = 321
C_HAS_DONE = 322
C_P_DONE = 323
C_HAS_NON_ARITH = 324

# Layer 2 outputs
C_ARITH_A = 325
C_ARITH_B = 326
C_ARITH_OUT_DIGIT = 327

# Layer 3a outputs
C_A_EFF = 328
C_B_EFF = 329
C_ARITH_ACTIVE = 330
C_READOUT_ACTIVE = 331
C_HAS_MORE_DIGITS = 332
C_READOUT_IN_RANGE = 333

# Wash-out demonstration channels
C_WASHOUT_SCRATCH = 334
C_WASHOUT_PROTECTED = 335

# Byte prediction logits subspace (induction + hand-set English priors)
C_READER_LOGITS = 336    # 336..591 (256 dims)

# Solver output logits subspace (32 dims: 0..9 -> ASCII '0'..'9', 10 -> '\n', 11..30 -> SIL_D*_C*, 31 -> SIL_DONE)
C_SOLVER_LOGITS = 592    # 592..623 (32 dims)


def _byte_bipolar_bits(b: int) -> np.ndarray:
    return np.array([1.0 if (b & (1 << i)) else -1.0 for i in range(8)], dtype=np.float32)


def _build_embeddings() -> np.ndarray:
    W_E = np.zeros((VOCAB_SIZE, D_MODEL), dtype=np.float32)
    arith_allowed = set(range(ord("0"), ord("9") + 1)) | {ord("+"), ord("=")}

    for b in range(256):
        W_E[b, C_ONEHOT_START + b] = 1.0
        W_E[b, C_BITS_LAG0 : C_BITS_LAG0 + 8] = _byte_bipolar_bits(b)
        W_E[b, C_CONST_1] = 1.0
        if ord("0") <= b <= ord("9"):
            W_E[b, C_IS_DIGIT] = 1.0
            W_E[b, C_DIGIT_VAL] = float(b - ord("0"))
        if b == ord("+"):
            W_E[b, C_IS_PLUS] = 1.0
        if b == ord("="):
            W_E[b, C_IS_EQ] = 1.0
        if b not in arith_allowed:
            W_E[b, C_IS_NON_ARITH] = 1.0

    # <BOS>
    W_E[BOS_TOKEN, C_CONST_1] = 1.0
    W_E[BOS_TOKEN, C_IS_BOS] = 1.0

    # Silent digit+carry tokens
    for carry in (0, 1):
        for digit in range(10):
            tid = sil_token_id(digit, carry)
            W_E[tid, C_CONST_1] = 1.0
            W_E[tid, C_IS_SIL_DIGIT] = 1.0
            W_E[tid, C_SIL_DIGIT_VAL] = float(digit)
            W_E[tid, C_SIL_CARRY_IN] = float(carry)

    # <SIL_DONE>
    W_E[SIL_DONE_TOKEN, C_CONST_1] = 1.0
    W_E[SIL_DONE_TOKEN, C_IS_SIL_DONE] = 1.0

    # <EOS>
    W_E[EOS_TOKEN, C_CONST_1] = 1.0
    W_E[EOS_TOKEN, C_IS_NON_ARITH] = 1.0
    return W_E


def _build_layer0_bos_position() -> TransformerLayer:
    """Layer 0: Uniform BOS attention -> inv_pos = 1/(t+1), then exact ReLU spline -> t, t^2."""
    W_Q = np.zeros((D_MODEL, 1), dtype=np.float32)
    W_K = np.zeros((D_MODEL, 1), dtype=np.float32)
    W_V = np.zeros((D_MODEL, 1), dtype=np.float32)
    W_V[C_IS_BOS, 0] = 1.0
    W_O = np.zeros((1, D_MODEL), dtype=np.float32)
    W_O[0, C_INV_POS] = 1.0
    h_bos = AttentionHead("L0_bos_inv_pos", W_Q, W_K, W_V, W_O, scale=1.0)

    n_knots = MAX_POS
    W_1 = np.zeros((D_MODEL, n_knots), dtype=np.float32)
    b_1 = np.zeros((n_knots,), dtype=np.float32)
    W_2 = np.zeros((n_knots, D_MODEL), dtype=np.float32)
    b_2 = np.zeros((D_MODEL,), dtype=np.float32)

    prev_slope_t = 0.0
    prev_slope_t2 = 0.0
    for k in range(n_knots):
        u_k = 1.0 / float(k + 1)
        u_next = 1.0 / float(k + 2)
        du = u_k - u_next
        slope_t = 1.0 / du
        slope_t2 = float((k + 1) ** 2 - k ** 2) / du
        W_1[C_INV_POS, k] = -1.0
        b_1[k] = u_k
        W_2[k, C_POS_T] = slope_t - prev_slope_t
        W_2[k, C_POS_T2] = slope_t2 - prev_slope_t2
        prev_slope_t = slope_t
        prev_slope_t2 = slope_t2

    ffn = FFNBlock("L0_inv_pos_to_t_spline", W_1, b_1, W_2, b_2)
    return TransformerLayer("L0_BOS_Position_Counter", [h_bos], ffn)


def _build_layer1_lag_and_delimiters() -> TransformerLayer:
    """Layer 1: Exact lag-shift heads (d=1..5) + arithmetic delimiter detectors."""
    heads: List[AttentionHead] = []

    lag_targets = [
        (1, C_BITS_LAG1),
        (2, C_BITS_LAG2),
        (3, C_BITS_LAG3),
        (4, C_BITS_LAG4),
        (5, C_BITS_LAG5),
    ]
    for d, out_start in lag_targets:
        W_Q = np.zeros((D_MODEL, 2), dtype=np.float32)
        b_Q = np.zeros((2,), dtype=np.float32)
        W_Q[C_POS_T, 0] = 2.0
        b_Q[0] = -2.0 * float(d)
        W_Q[C_CONST_1, 1] = -1.0

        W_K = np.zeros((D_MODEL, 2), dtype=np.float32)
        W_K[C_POS_T, 0] = 1.0
        W_K[C_POS_T2, 1] = 1.0

        W_V = np.zeros((D_MODEL, 8), dtype=np.float32)
        W_O = np.zeros((8, D_MODEL), dtype=np.float32)
        for i in range(8):
            W_V[C_BITS_LAG0 + i, i] = 1.0
            W_O[i, out_start + i] = 1.0

        heads.append(
            AttentionHead(f"L1_lag_shift_{d}", W_Q, W_K, W_V, W_O, b_Q=b_Q, scale=12.0)
        )

    def make_detector(name: str, flag_ch: int, out_has: int, out_pos: int | None) -> AttentionHead:
        W_Q = np.zeros((D_MODEL, 1), dtype=np.float32)
        W_Q[C_CONST_1, 0] = 1.0
        W_K = np.zeros((D_MODEL, 1), dtype=np.float32)
        W_K[flag_ch, 0] = 40.0
        W_K[C_IS_BOS, 0] = 20.0
        d_v = 2 if out_pos is not None else 1
        W_V = np.zeros((D_MODEL, d_v), dtype=np.float32)
        W_O = np.zeros((d_v, D_MODEL), dtype=np.float32)
        W_V[flag_ch, 0] = 1.0
        W_O[0, out_has] = 1.0
        if out_pos is not None:
            W_V[C_POS_T, 1] = 1.0
            W_O[1, out_pos] = 1.0
        return AttentionHead(name, W_Q, W_K, W_V, W_O, scale=1.0)

    heads.append(make_detector("L1_find_plus", C_IS_PLUS, C_HAS_PLUS, C_P_PLUS))
    heads.append(make_detector("L1_find_eq", C_IS_EQ, C_HAS_EQ, C_P_EQ))
    heads.append(make_detector("L1_find_done", C_IS_SIL_DONE, C_HAS_DONE, C_P_DONE))
    heads.append(make_detector("L1_find_non_arith", C_IS_NON_ARITH, C_HAS_NON_ARITH, None))

    W_1 = np.zeros((D_MODEL, 1), dtype=np.float32)
    b_1 = np.zeros((1,), dtype=np.float32)
    W_2 = np.zeros((1, D_MODEL), dtype=np.float32)
    b_2 = np.zeros((D_MODEL,), dtype=np.float32)
    W_1[C_CONST_1, 0] = 1.0
    W_2[0, C_WASHOUT_SCRATCH] = 12345.678
    W_2[0, C_WASHOUT_PROTECTED] = 42.0
    ffn = FFNBlock("L1_init_washout_demo", W_1, b_1, W_2, b_2)

    return TransformerLayer("L1_LagShift_And_Router", heads, ffn)


def _build_layer2_induction_and_fetch(enable_induction: bool = True) -> TransformerLayer:
    """Layer 2: Multi-order suffix-copy induction heads (orders 1..5) + arithmetic fetch heads."""
    heads: List[AttentionHead] = []

    if enable_induction:
        order_weights = {1: 1.6, 2: 2.8, 3: 4.0, 4: 5.2, 5: 6.4}
        lag_cols = [C_BITS_LAG0, C_BITS_LAG1, C_BITS_LAG2, C_BITS_LAG3, C_BITS_LAG4, C_BITS_LAG5]

        for k in range(1, 6):
            d_k = 8 * k + 1
            W_Q = np.zeros((D_MODEL, d_k), dtype=np.float32)
            W_K = np.zeros((D_MODEL, d_k), dtype=np.float32)
            for m in range(k):
                q_src = lag_cols[m]
                k_src = lag_cols[m + 1]
                for b in range(8):
                    W_Q[q_src + b, 8 * m + b] = 1.0
                    W_K[k_src + b, 8 * m + b] = 1.0
            W_Q[C_CONST_1, 8 * k] = 1.0
            W_K[C_IS_BOS, 8 * k] = float(8 * k - 1.0)
            W_K[C_POS_T, 8 * k] = 0.0008

            W_V = np.zeros((D_MODEL, 256), dtype=np.float32)
            W_O = np.zeros((256, D_MODEL), dtype=np.float32)
            w_out = order_weights[k]
            for byte_id in range(256):
                W_V[C_ONEHOT_START + byte_id, byte_id] = 1.0
                W_O[byte_id, C_READER_LOGITS + byte_id] = w_out

            heads.append(
                AttentionHead(
                    f"L2_induction_order_{k}",
                    W_Q,
                    W_K,
                    W_V,
                    W_O,
                    scale=6.0,
                    strictly_causal=True,
                )
            )

    def make_arith_fetch(
        name: str,
        target_weights: Dict[int, float],
        target_bias: float,
        val_ch: int,
        out_ch: int,
    ) -> AttentionHead:
        W_Q = np.zeros((D_MODEL, 2), dtype=np.float32)
        b_Q = np.zeros((2,), dtype=np.float32)
        for ch, w in target_weights.items():
            W_Q[ch, 0] = 2.0 * w
        b_Q[0] = 2.0 * target_bias
        W_Q[C_CONST_1, 1] = -1.0

        W_K = np.zeros((D_MODEL, 2), dtype=np.float32)
        W_K[C_POS_T, 0] = 1.0
        W_K[C_POS_T2, 1] = 1.0

        W_V = np.zeros((D_MODEL, 1), dtype=np.float32)
        W_V[val_ch, 0] = 1.0
        W_O = np.zeros((1, D_MODEL), dtype=np.float32)
        W_O[0, out_ch] = 1.0
        return AttentionHead(name, W_Q, W_K, W_V, W_O, b_Q=b_Q, scale=12.0)

    heads.append(
        make_arith_fetch(
            "L2_arith_fetch_a",
            {C_P_PLUS: 1.0, C_P_EQ: 1.0, C_POS_T: -1.0},
            -1.0,
            C_DIGIT_VAL,
            C_ARITH_A,
        )
    )
    heads.append(
        make_arith_fetch(
            "L2_arith_fetch_b",
            {C_P_EQ: 2.0, C_POS_T: -1.0},
            -1.0,
            C_DIGIT_VAL,
            C_ARITH_B,
        )
    )
    heads.append(
        make_arith_fetch(
            "L2_arith_fetch_readout",
            {C_P_DONE: 2.0, C_POS_T: -1.0},
            -1.0,
            C_SIL_DIGIT_VAL,
            C_ARITH_OUT_DIGIT,
        )
    )

    return TransformerLayer("L2_Induction_And_ArithFetch", heads, ffn=None)


def _build_layer3a_gating_and_washout() -> TransformerLayer:
    """Layer 3a: Range gating for arithmetic operands + IEEE-754 float32 +-2^124 wash-out."""
    n_h = 10
    W_1 = np.zeros((D_MODEL, n_h), dtype=np.float32)
    b_1 = np.zeros((n_h,), dtype=np.float32)
    W_2 = np.zeros((n_h, D_MODEL), dtype=np.float32)
    b_2 = np.zeros((D_MODEL,), dtype=np.float32)

    # 0, 1: a_in_range
    for idx, bias in ((0, -1.0), (1, -2.0)):
        W_1[C_P_PLUS, idx] = 1.0
        W_1[C_P_EQ, idx] = 1.0
        W_1[C_POS_T, idx] = -1.0
        b_1[idx] = bias
    W_2[0, C_A_EFF] = 1.0
    W_2[1, C_A_EFF] = -1.0

    # 2, 3: b_in_range
    for idx, bias in ((2, -1.0), (3, -2.0)):
        W_1[C_P_EQ, idx] = 2.0
        W_1[C_POS_T, idx] = -1.0
        W_1[C_P_PLUS, idx] = -1.0
        b_1[idx] = bias
    W_2[2, C_B_EFF] = 1.0
    W_2[3, C_B_EFF] = -1.0

    # 4, 5: arith_active
    for idx, bias in ((4, -3.0), (5, -4.0)):
        W_1[C_HAS_PLUS, idx] = 2.0
        W_1[C_HAS_EQ, idx] = 2.0
        W_1[C_HAS_DONE, idx] = -2.0
        W_1[C_HAS_NON_ARITH, idx] = -2.0
        b_1[idx] = bias
    W_2[4, C_ARITH_ACTIVE] = 1.0
    W_2[5, C_ARITH_ACTIVE] = -1.0

    # 6, 7: readout_active
    for idx, bias in ((6, -5.0), (7, -6.0)):
        W_1[C_HAS_PLUS, idx] = 2.0
        W_1[C_HAS_EQ, idx] = 2.0
        W_1[C_HAS_DONE, idx] = 2.0
        W_1[C_HAS_NON_ARITH, idx] = -2.0
        b_1[idx] = bias
    W_2[6, C_READOUT_ACTIVE] = 1.0
    W_2[7, C_READOUT_ACTIVE] = -1.0

    # 8, 9: readout_in_range
    for idx, bias in ((8, -1.0), (9, -2.0)):
        W_1[C_P_DONE, idx] = 2.0
        W_1[C_POS_T, idx] = -1.0
        W_1[C_P_EQ, idx] = -1.0
        b_1[idx] = bias
    W_2[8, C_READOUT_IN_RANGE] = 1.0
    W_2[9, C_READOUT_IN_RANGE] = -1.0

    # has_more_digits = a_in_range + b_in_range
    W_2[0, C_HAS_MORE_DIGITS] = 1.0
    W_2[1, C_HAS_MORE_DIGITS] = -1.0
    W_2[2, C_HAS_MORE_DIGITS] = 1.0
    W_2[3, C_HAS_MORE_DIGITS] = -1.0

    washout = np.zeros((D_MODEL,), dtype=np.float32)
    washout[C_WASHOUT_SCRATCH] = np.float32(2.0 ** 124)

    ffn = FFNBlock("L3a_arith_gate_and_washout", W_1, b_1, W_2, b_2, washout_bias=washout)
    return TransformerLayer("L3a_ArithGate_And_Float32Washout", [], ffn)


def _build_layer3b_gated_b() -> TransformerLayer:
    """Layer 3b: Zero out arith_b when b_in_range == 0."""
    W_1 = np.zeros((D_MODEL, 1), dtype=np.float32)
    b_1 = np.zeros((1,), dtype=np.float32)
    W_2 = np.zeros((1, D_MODEL), dtype=np.float32)
    b_2 = np.zeros((D_MODEL,), dtype=np.float32)

    W_1[C_ARITH_B, 0] = 1.0
    W_1[C_B_EFF, 0] = -20.0
    W_2[0, C_ARITH_B] = -1.0

    ffn = FFNBlock("L3b_gate_b_operand", W_1, b_1, W_2, b_2)
    return TransformerLayer("L3b_Gate_B_Operand", [], ffn)


def _hand_set_english_priors() -> Tuple[Dict[int, float], Dict[Tuple[int, int], float]]:
    """Hand-set English linguistic priors (ZERO corpus counting)."""
    unigram: Dict[int, float] = {}
    unigram[ord(" ")] = 3.2
    for ch, w in [
        ("e", 3.0), ("t", 2.7), ("a", 2.65), ("o", 2.55), ("i", 2.5),
        ("n", 2.5), ("s", 2.4), ("r", 2.35), ("h", 2.25), ("l", 2.05),
        ("d", 2.05), ("c", 1.85), ("u", 1.8), ("m", 1.75), ("f", 1.65),
        ("p", 1.6), ("g", 1.6), ("w", 1.55), ("y", 1.5), ("b", 1.4),
        ("v", 1.2), ("k", 1.0), ("x", 0.5), ("j", 0.4), ("q", 0.35), ("z", 0.35),
    ]:
        unigram[ord(ch)] = w
    for c in range(ord("A"), ord("Z") + 1):
        unigram[c] = 0.65
    for c in range(ord("0"), ord("9") + 1):
        unigram[c] = 0.55
    for ch, w in [(",", 1.5), (".", 1.5), ("-", 0.9), ("\n", 1.0), ("'", 0.8), ("(", 0.6), (")", 0.6), (":", 0.5), (";", 0.3)]:
        unigram[ord(ch)] = w

    bigrams: Dict[Tuple[int, int], float] = {}

    def add_b(prev: str, nexts: Dict[str, float]) -> None:
        p = ord(prev)
        for ch, val in nexts.items():
            bigrams[(p, ord(ch))] = val

    add_b("q", {"u": 5.5})
    add_b("Q", {"u": 5.5})
    add_b("t", {"h": 2.4, "i": 1.3, "e": 1.2, "o": 1.2, " ": 1.4, "a": 0.9, "r": 0.9})
    add_b("T", {"h": 3.0, "o": 1.2, "a": 1.0, "e": 1.0, "i": 1.0})
    add_b("h", {"e": 2.5, "a": 1.5, "i": 1.4, "o": 1.1, " ": 0.9})
    add_b("e", {" ": 1.8, "r": 1.4, "d": 1.3, "n": 1.3, "s": 1.2, "a": 1.0, "l": 0.9})
    add_b("a", {"n": 1.6, "t": 1.3, "r": 1.3, "l": 1.2, "s": 1.1, " ": 0.8, "i": 0.8})
    add_b("i", {"n": 1.8, "s": 1.4, "t": 1.3, "o": 1.1, "c": 1.0, "l": 0.9, "e": 0.8})
    add_b("n", {" ": 1.5, "d": 1.5, "g": 1.5, "t": 1.3, "e": 1.1, "s": 1.0, "o": 0.9})
    add_b("o", {"n": 1.6, "r": 1.5, "u": 1.3, "f": 1.4, " ": 1.0, "m": 1.0, "t": 0.9})
    add_b("r", {"e": 1.6, " ": 1.3, "o": 1.1, "i": 1.1, "a": 1.1, "s": 1.0, "t": 0.9})
    add_b("s", {" ": 1.9, "t": 1.3, "e": 1.2, "i": 1.0, "o": 0.9, "h": 0.9})
    add_b("d", {" ": 2.1, "e": 1.2, "i": 1.0, "a": 0.9, "o": 0.8})
    add_b("l", {"e": 1.4, "l": 1.3, "y": 1.3, "i": 1.1, " ": 1.1, "a": 1.0, "o": 1.0})
    add_b("c", {"o": 1.5, "e": 1.4, "h": 1.4, "a": 1.3, "t": 1.2, "i": 1.0, "k": 1.0})
    add_b("w", {"h": 1.6, "a": 1.5, "i": 1.4, "e": 1.3, "o": 1.3})
    add_b("g", {" ": 1.6, "e": 1.2, "h": 1.1, "r": 1.0, "a": 0.9, "o": 0.9})
    add_b("f", {" ": 1.6, "o": 1.5, "r": 1.2, "i": 1.1, "e": 1.0, "a": 1.0})
    add_b("y", {" ": 2.3, ",": 1.0, ".": 1.0, "o": 0.9})
    add_b(" ", {"t": 1.8, "a": 1.6, "i": 1.4, "o": 1.4, "s": 1.3, "w": 1.2, "c": 1.1, "p": 1.0, "b": 1.0, "f": 1.0, "m": 1.0, "h": 1.0, "d": 0.9, "r": 0.9})
    add_b(",", {" ": 4.5})
    add_b(".", {" ": 3.8, "\n": 2.2})
    add_b(":", {" ": 3.5, "\n": 1.8})
    add_b(";", {" ": 3.5})
    add_b("(", {"a": 0.8, "t": 0.8, "1": 1.0, "2": 1.0})
    add_b("\n", {"\n": 1.5, "T": 1.2, "I": 1.1, "A": 1.0, "S": 1.0, "C": 0.9, "#": 0.9, "-": 0.9})
    for d1 in "0123456789":
        add_b(d1, {d2: 1.5 for d2 in "0123456789"})
        bigrams[(ord(d1), ord(" "))] = 1.4
        bigrams[(ord(d1), ord(","))] = 1.0
        bigrams[(ord(d1), ord("."))] = 1.0

    return unigram, bigrams


def _build_layer3c_solver_and_priors() -> TransformerLayer:
    """Layer 3c: Exact silent-token adder FFN + reverse-readout FFN + English bigram priors."""
    _, bigrams = _hand_set_english_priors()
    by_prev: Dict[int, List[Tuple[int, float]]] = {}
    for (p, nxt), w in bigrams.items():
        by_prev.setdefault(p, []).append((nxt, w))
    prev_bytes = sorted(by_prev.keys())

    n_sum = 20 * 3
    n_done = 1
    n_read = 10 * 3
    n_read_done = 1
    n_bi = len(prev_bytes)
    n_total = n_sum + n_done + n_read + n_read_done + n_bi

    W_1 = np.zeros((D_MODEL, n_total), dtype=np.float32)
    b_1 = np.zeros((n_total,), dtype=np.float32)
    W_2 = np.zeros((n_total, D_MODEL), dtype=np.float32)
    b_2 = np.zeros((D_MODEL,), dtype=np.float32)

    idx = 0
    for v in range(20):
        digit = v % 10
        carry = v // 10
        out_slot = C_SOLVER_LOGITS + 11 + carry * 10 + digit
        for offset, coeff in ((0.5, 1.0), (0.0, -2.0), (-0.5, 1.0)):
            W_1[C_ARITH_A, idx] = 1.0
            W_1[C_ARITH_B, idx] = 1.0
            W_1[C_SIL_CARRY_IN, idx] = 1.0
            W_1[C_ARITH_ACTIVE, idx] = 30.0
            b_1[idx] = float(-v + offset - 30.0)
            W_2[idx, out_slot] = coeff * 100.0
            idx += 1

    # Emit <SIL_DONE> when arith_active==1, has_more_digits==0, sil_carry_in==0
    W_1[C_ARITH_ACTIVE, idx] = 1.0
    W_1[C_HAS_MORE_DIGITS, idx] = -2.0
    W_1[C_SIL_CARRY_IN, idx] = -2.0
    b_1[idx] = -0.5
    W_2[idx, C_SOLVER_LOGITS + 31] = 160.0
    idx += 1

    # Reverse readout bumps for arith_out_digit in 0..9
    for d in range(10):
        out_slot = C_SOLVER_LOGITS + d
        for offset, coeff in ((0.5, 1.0), (0.0, -2.0), (-0.5, 1.0)):
            W_1[C_ARITH_OUT_DIGIT, idx] = 1.0
            W_1[C_READOUT_ACTIVE, idx] = 30.0
            W_1[C_READOUT_IN_RANGE, idx] = 30.0
            b_1[idx] = float(-d + offset - 60.0)
            W_2[idx, out_slot] = coeff * 100.0
            idx += 1

    # Emit newline when readout_active==1 and readout_in_range==0
    W_1[C_READOUT_ACTIVE, idx] = 1.0
    W_1[C_READOUT_IN_RANGE, idx] = -2.0
    b_1[idx] = -0.5
    W_2[idx, C_SOLVER_LOGITS + 10] = 160.0
    idx += 1

    # Hand-set English bigram priors
    for p in prev_bytes:
        W_1[C_ONEHOT_START + p, idx] = 1.0
        for nxt, w in by_prev[p]:
            W_2[idx, C_READER_LOGITS + nxt] = w
        idx += 1

    ffn = FFNBlock("L3c_solver_and_english_priors", W_1, b_1, W_2, b_2)
    return TransformerLayer("L3c_Solver_And_EnglishPriors", [], ffn)


def _build_unembedding() -> Tuple[np.ndarray, np.ndarray]:
    W_U = np.zeros((D_MODEL, VOCAB_SIZE), dtype=np.float32)
    b_U = np.zeros((VOCAB_SIZE,), dtype=np.float32)

    unigram, _ = _hand_set_english_priors()
    for b in range(256):
        W_U[C_READER_LOGITS + b, b] = 1.0
        b_U[b] = unigram.get(b, -5.0)

    b_U[BOS_TOKEN] = -30.0
    for t in range(SIL_BASE, VOCAB_SIZE):
        b_U[t] = -30.0

    for d in range(10):
        W_U[C_SOLVER_LOGITS + d, ord("0") + d] = 1.0
    W_U[C_SOLVER_LOGITS + 10, ord("\n")] = 1.0
    for carry in (0, 1):
        for d in range(10):
            W_U[C_SOLVER_LOGITS + 11 + carry * 10 + d, sil_token_id(d, carry)] = 1.0
    W_U[C_SOLVER_LOGITS + 31, SIL_DONE_TOKEN] = 1.0

    return W_U, b_U


def compile_mini_loch_ericht(enable_induction: bool = True) -> DecoderOnlyTransformer:
    """Compile the complete zero-training Mini-Loch-Ericht Transformer."""
    W_E = _build_embeddings()
    layers = [
        _build_layer0_bos_position(),
        _build_layer1_lag_and_delimiters(),
        _build_layer2_induction_and_fetch(enable_induction=enable_induction),
        _build_layer3a_gating_and_washout(),
        _build_layer3b_gated_b(),
        _build_layer3c_solver_and_priors(),
    ]
    W_U, b_U = _build_unembedding()
    return DecoderOnlyTransformer(W_E=W_E, layers=layers, W_U=W_U, b_U=b_U)
