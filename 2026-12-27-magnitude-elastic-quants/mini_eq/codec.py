"""嵌套二元位平面编码器（trellis-lite 简化版）与官方块布局打包。

注意：这是简化版，不是 Magnitude 原版 trellis 编码。原版对每个块在 trellis 状态图上
做联合搜索；这里每个位平面只带一个很小的 “init/偏移状态”（平面 0 为 2 字节，之后每个
平面 1 字节），按 MSB 优先逐平面做贪心残差编码：第 p 个平面的比特只取决于前面平面的残差，
因此 EQk 解码只取前 k 个平面，天然嵌套。

块布局（与官方一致，按“平面追加”顺序排列，使低档文件是高档文件的字节前缀）：
  EQ1 35 B = 1 B UE4M3 scale + 2 B init0 + 32 B plane0
  EQ2 68 B = EQ1 + 1 B init1 + 32 B plane1
  EQ3 101 B = EQ2 + 1 B init2 + 32 B plane2
  EQ4 134 B = EQ3 + 1 B init3 + 32 B plane3
文件采用“平面主序”：先写所有块的 EQ1 记录，再依次追加所有块的 (init_p, plane_p)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ue4m3 import ue4m3_ceil, ue4m3_dequantize, ue4m3_quantize

BLOCK = 256
TIER_BLOCK_BYTES = {1: 35, 2: 68, 3: 101, 4: 134}
TIER_BPW = {k: TIER_BLOCK_BYTES[k] * 8 / BLOCK for k in TIER_BLOCK_BYTES}
PLANE_WEIGHTS = (8, 4, 2, 1)

# init 状态的离散网格
P0_OFFSETS = np.linspace(-0.5, 0.5, 16, dtype=np.float32)          # 4 bit
P0_SCALES = np.linspace(0.35, 1.10, 16, dtype=np.float32)          # 4 bit
LATER_OFFSET_FRACS = np.linspace(-0.5, 0.5, 16, dtype=np.float32)  # 4 bit，相对当前平面幅度
LATER_SCALE_MULTS = np.linspace(0.0, 1.5, 16, dtype=np.float32)  # 含 0：该平面可不修正，保证逐平面 MSE 不增    # 4 bit


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """bits: (..., 256) 0/1 -> (..., 32) uint8，MSB 优先。"""
    return np.packbits(np.asarray(bits, dtype=np.uint8), axis=-1, bitorder="big")


def unpack_bits(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="big")


@dataclass
class NestedCodes:
    shape: tuple                 # 原始二维权重形状 (rows, cols)
    padded_cols: int
    scale_codes: np.ndarray      # (nblocks,) uint8
    inits: list                  # 4 个 (nblocks,) uint8
    planes: list                 # 4 个 (nblocks, 32) uint8
    tensor_scale: float = 1.0    # 每张量 F32 .scale
    row_scale: np.ndarray | None = None  # 每行 F16 .row_scale（编码时的初始值）
    meta: dict = field(default_factory=dict)

    @property
    def nblocks(self) -> int:
        return int(self.scale_codes.shape[0])


def _bits_for(residual: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return residual >= offset


def encode_blocks(u: np.ndarray):
    """对归一化后的块 u (nblocks, 256)（约在 [-1, 1]）做 4 平面贪心残差编码。

    返回 scale_codes、inits、planes，以及每档在归一化域的重建。
    """
    u = np.asarray(u, dtype=np.float32)
    n = u.shape[0]
    maxabs = np.max(np.abs(u), axis=1)
    scale_codes = ue4m3_quantize(ue4m3_ceil(maxabs))
    scale = ue4m3_dequantize(scale_codes)
    safe = np.where(scale > 0, scale, 1.0).astype(np.float32)
    t = u / safe[:, None]

    inits, planes, recons = [], [], []
    recon = np.zeros_like(t)
    residual = t.copy()
    amp_prev = None
    for p in range(4):
        if p == 0:
            best = np.full(n, np.inf, dtype=np.float32)
            best_code = np.zeros(n, dtype=np.uint8)
            best_rec = np.zeros_like(t)
            for oi, o in enumerate(P0_OFFSETS):
                bits = _bits_for(residual, o)
                sgn = np.where(bits, 1.0, -1.0).astype(np.float32)
                for si, a in enumerate(P0_SCALES):
                    rec = o + a * sgn
                    err = np.mean((residual - rec) ** 2, axis=1)
                    upd = err < best
                    if np.any(upd):
                        best = np.where(upd, err, best)
                        best_code = np.where(upd, oi * 16 + si, best_code).astype(np.uint8)
                        best_rec[upd] = rec[upd]
            code = best_code
            rec = best_rec
            amp_prev = P0_SCALES[code & 15]
            bits = _bits_for(residual, P0_OFFSETS[code >> 4][:, None])
        else:
            base_amp = amp_prev / 2.0
            best = np.full(n, np.inf, dtype=np.float32)
            best_code = np.zeros(n, dtype=np.uint8)
            best_rec = np.zeros_like(t)
            for oi, f in enumerate(LATER_OFFSET_FRACS):
                for si, m in enumerate(LATER_SCALE_MULTS):
                    a = base_amp * m
                    o = f * a
                    bits_c = _bits_for(residual, o[:, None])
                    sgn = np.where(bits_c, 1.0, -1.0).astype(np.float32)
                    r = o[:, None] + a[:, None] * sgn
                    err = np.mean((residual - r) ** 2, axis=1)
                    upd = err < best
                    if np.any(upd):
                        best = np.where(upd, err, best)
                        best_code = np.where(upd, oi * 16 + si, best_code).astype(np.uint8)
                        best_rec[upd] = r[upd]
            code = best_code
            rec = best_rec
            a = base_amp * LATER_SCALE_MULTS[code & 15]
            o = LATER_OFFSET_FRACS[code >> 4] * a
            bits = _bits_for(residual, o[:, None])
            amp_prev = a
        inits.append(code)
        planes.append(pack_bits(bits))
        recon = recon + rec
        residual = residual - rec
        recons.append(recon * scale[:, None])
    return scale_codes, inits, planes, recons


def decode_blocks(scale_codes, inits, planes, k: int) -> np.ndarray:
    """只用前 k 个平面解码（归一化域 × 块 scale）。"""
    scale = ue4m3_dequantize(scale_codes)
    n = scale.shape[0]
    recon = np.zeros((n, BLOCK), dtype=np.float32)
    amp_prev = None
    for p in range(k):
        code = inits[p]
        bits = unpack_bits(planes[p]).astype(bool)
        sgn = np.where(bits, 1.0, -1.0).astype(np.float32)
        if p == 0:
            o = P0_OFFSETS[code >> 4]
            a = P0_SCALES[code & 15]
        else:
            a = amp_prev / 2.0 * LATER_SCALE_MULTS[code & 15]
            o = LATER_OFFSET_FRACS[code >> 4] * a
        amp_prev = a
        recon += o[:, None] + a[:, None] * sgn
    return recon * scale[:, None]


def encode_nested(w: np.ndarray, use_rht: bool = True, signs=None) -> NestedCodes:
    """对二维权重 (rows, cols) 做一次嵌套编码。

    步骤：可选 RHT256（沿输入维）→ 每行 F16 row_scale 归一化 → 每张量 F32 scale 归一化
    → 每 256 块 UE4M3 scale + 4 个位平面。
    """
    from .rht import rht_forward

    w = np.asarray(w, dtype=np.float32)
    rows, cols = w.shape
    padded = int(np.ceil(cols / BLOCK) * BLOCK)
    wp = np.zeros((rows, padded), dtype=np.float32)
    wp[:, :cols] = w
    if use_rht:
        wp = rht_forward(wp, signs)
    row_scale = np.max(np.abs(wp), axis=1).astype(np.float16)
    rs = row_scale.astype(np.float32)
    rs_safe = np.where(rs > 0, rs, 1.0)
    wn = wp / rs_safe[:, None]
    tensor_scale = float(np.max(np.abs(wn))) if wn.size else 1.0
    if tensor_scale == 0:
        tensor_scale = 1.0
    u = wn / tensor_scale
    blocks = u.reshape(-1, BLOCK)
    scale_codes, inits, planes, _ = encode_blocks(blocks)
    return NestedCodes(shape=(rows, cols), padded_cols=padded, scale_codes=scale_codes,
                       inits=inits, planes=planes, tensor_scale=tensor_scale,
                       row_scale=row_scale, meta={"use_rht": use_rht})


def decode_nested(codes: NestedCodes, k: int, row_scale: np.ndarray | None = None,
                  signs=None) -> np.ndarray:
    from .rht import rht_inverse

    rows, cols = codes.shape
    rs = codes.row_scale if row_scale is None else row_scale
    u = decode_blocks(codes.scale_codes, codes.inits, codes.planes, k)
    wn = u.reshape(rows, codes.padded_cols) * np.float32(codes.tensor_scale)
    wp = wn * rs.astype(np.float32)[:, None]
    if codes.meta.get("use_rht", True):
        wp = rht_inverse(wp, signs)
    return wp[:, :cols].astype(np.float32)


# ---------------------------------------------------------------- 打包 / 文件

def pack_tier_sections(codes: NestedCodes) -> list[bytes]:
    """返回 4 个段：段 0 = 所有块的 EQ1 记录；段 p = 所有块的 (init_p, plane_p)。"""
    n = codes.nblocks
    base = np.zeros((n, 35), dtype=np.uint8)
    base[:, 0] = codes.scale_codes
    base[:, 1] = codes.inits[0]          # init0 第 1 字节（偏移+幅度网格索引）
    base[:, 2] = 0                       # init0 第 2 字节：保留（简化版未使用，置 0）
    base[:, 3:] = codes.planes[0]
    sections = [base.tobytes()]
    for p in range(1, 4):
        sec = np.zeros((n, 33), dtype=np.uint8)
        sec[:, 0] = codes.inits[p]
        sec[:, 1:] = codes.planes[p]
        sections.append(sec.tobytes())
    return sections


def unpack_tier_sections(sections: list[bytes], nblocks: int, k: int):
    base = np.frombuffer(sections[0], dtype=np.uint8).reshape(nblocks, 35)
    scale_codes = base[:, 0].copy()
    inits = [base[:, 1].copy()]
    planes = [base[:, 3:].copy()]
    for p in range(1, k):
        sec = np.frombuffer(sections[p], dtype=np.uint8).reshape(nblocks, 33)
        inits.append(sec[:, 0].copy())
        planes.append(sec[:, 1:].copy())
    return scale_codes, inits, planes


def write_nested_files(code_list: list[NestedCodes], prefix: str) -> dict:
    """把多个张量写成 EQ1..EQ4 四个文件；EQk 文件 = 前 k 段拼接，因此是 EQ4 的字节前缀。

    伴随文件：每张量 F32 .scale、每行 F16 .row_scale。
    """
    per_tensor = [pack_tier_sections(c) for c in code_list]
    paths = {}
    for k in range(1, 5):
        blob = b"".join(per_tensor[t][s] for s in range(k) for t in range(len(code_list)))
        path = f"{prefix}_EQ{k}.meq"
        with open(path, "wb") as f:
            f.write(blob)
        paths[k] = path
    with open(f"{prefix}.scale.f32", "wb") as f:
        f.write(np.array([c.tensor_scale for c in code_list], dtype="<f4").tobytes())
    with open(f"{prefix}.row_scale.f16", "wb") as f:
        for c in code_list:
            f.write(c.row_scale.astype("<f2").tobytes())
    return paths


def read_nested_file(path: str, code_list: list[NestedCodes], k: int) -> list[tuple]:
    """从 EQk 文件读回各张量前 k 个平面的编码（只依赖文件内容）。"""
    with open(path, "rb") as f:
        blob = f.read()
    n_t = len(code_list)
    sizes = [[len(s) for s in pack_tier_sections(c)] for c in code_list]
    out = [[] for _ in range(n_t)]
    pos = 0
    for s in range(k):
        for t in range(n_t):
            sz = sizes[t][s]
            out[t].append(blob[pos:pos + sz])
            pos += sz
    if pos != len(blob):
        raise ValueError("file size mismatch")
    res = []
    for t in range(n_t):
        res.append(unpack_tier_sections(out[t], code_list[t].nblocks, k))
    return res


# ---------------------------------------------------------------- 独立 RTN 基线

def rtn_quantize(w: np.ndarray, bits: int, use_rht: bool = True, signs=None):
    """每档独立的 round-to-nearest 对称量化（每 256 块一个 UE4M3 scale）。"""
    from .rht import rht_forward

    w = np.asarray(w, dtype=np.float32)
    rows, cols = w.shape
    padded = int(np.ceil(cols / BLOCK) * BLOCK)
    wp = np.zeros((rows, padded), dtype=np.float32)
    wp[:, :cols] = w
    if use_rht:
        wp = rht_forward(wp, signs)
    blocks = wp.reshape(-1, BLOCK)
    qmax = (2 ** (bits - 1)) - 1 if bits > 1 else 1
    maxabs = np.max(np.abs(blocks), axis=1)
    if bits > 1:
        base = maxabs / qmax
        mults = np.linspace(0.4, 1.3, 19, dtype=np.float32)
    else:
        base = np.mean(np.abs(blocks), axis=1)  # 1-bit：最优对称幅度为平均绝对值
        mults = np.linspace(0.6, 1.4, 17, dtype=np.float32)
    # 在 UE4M3 网格上搜索使块 MSE 最小的步长（仍是逐元素 round-to-nearest）
    best = np.full(blocks.shape[0], np.inf, dtype=np.float32)
    sc = np.zeros(blocks.shape[0], dtype=np.uint8)
    q = np.zeros_like(blocks)
    for m in mults:
        sc_c = ue4m3_quantize(base * m)
        step = ue4m3_dequantize(sc_c)
        safe = np.where(step > 0, step, 1.0)
        if bits > 1:
            q_c = np.clip(np.rint(blocks / safe[:, None]), -qmax, qmax)
        else:
            q_c = np.where(blocks >= 0, 1.0, -1.0)
        err = np.mean((blocks - q_c * step[:, None]) ** 2, axis=1)
        upd = err < best
        if np.any(upd):
            best = np.where(upd, err, best)
            sc = np.where(upd, sc_c, sc).astype(np.uint8)
            q[upd] = q_c[upd]
    return {"shape": (rows, cols), "padded": padded, "bits": bits, "scale_codes": sc,
            "q": q.astype(np.int8), "use_rht": use_rht}


def rtn_dequantize(st: dict, signs=None) -> np.ndarray:
    from .rht import rht_inverse

    step = ue4m3_dequantize(st["scale_codes"])
    wp = (st["q"].astype(np.float32) * step[:, None]).reshape(st["shape"][0], st["padded"])
    if st["use_rht"]:
        wp = rht_inverse(wp, signs)
    return wp[:, :st["shape"][1]].astype(np.float32)


def write_rtn_file(states: list[dict], path: str) -> int:
    """独立 RTN 文件：每块 1 B scale + bits*32 B 打包码。返回字节数。"""
    blob = b""
    for st in states:
        bits = st["bits"]
        q = st["q"].astype(np.int16)
        if bits == 1:
            codes = (q > 0).astype(np.uint8)
            packed = pack_bits(codes)
        else:
            qmax = 2 ** (bits - 1) - 1
            codes = (q + qmax).astype(np.uint8)  # 偏移到无符号
            bitarr = ((codes[..., None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
            packed = np.packbits(bitarr.reshape(codes.shape[0], -1), axis=-1, bitorder="big")
        rec = np.concatenate([st["scale_codes"][:, None], packed], axis=1)
        blob += rec.tobytes()
    with open(path, "wb") as f:
        f.write(blob)
    return len(blob)
