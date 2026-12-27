"""Mini-Elastic-Quants 单元测试：python3 -m unittest discover -s tests -v"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from mini_eq.codec import (TIER_BLOCK_BYTES, decode_blocks, decode_nested, encode_nested,  # noqa: E402
                           pack_bits, read_nested_file, rtn_dequantize, rtn_quantize, unpack_bits,
                           write_nested_files)
from mini_eq.metrics import fidelity  # noqa: E402
from mini_eq.model import forward, inject_weight_outliers, make_data, train_mlp  # noqa: E402
from mini_eq.qad import fit_row_scales_ls  # noqa: E402
from mini_eq.rht import fwht, rht_forward, rht_inverse, shared_signs  # noqa: E402
from mini_eq.ue4m3 import UE4M3_MAX, UE4M3_TABLE, ue4m3_ceil, ue4m3_dequantize, ue4m3_quantize  # noqa: E402


class TestRHT(unittest.TestCase):
    def test_fwht_matches_dense_hadamard(self):
        n = 16
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        x = np.random.default_rng(0).standard_normal((3, n)).astype(np.float32)
        np.testing.assert_allclose(fwht(x), x @ H, atol=1e-4)

    def test_inverse_roundtrip(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((20, 512)).astype(np.float32)
        x[:, 7] *= 30
        err = np.max(np.abs(rht_inverse(rht_forward(x)) - x))
        self.assertLess(err, 1e-5)
        xd = x.astype(np.float64) * 1000
        err64 = np.max(np.abs(rht_inverse(rht_forward(xd, dtype=np.float64), dtype=np.float64) - xd))
        self.assertLess(err64, 1e-5)

    def test_norm_preserved_and_deterministic(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((8, 256)).astype(np.float32)
        y = rht_forward(x)
        np.testing.assert_allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1), rtol=1e-5)
        np.testing.assert_array_equal(shared_signs(), shared_signs())
        np.testing.assert_array_equal(y, rht_forward(x))

    def test_outlier_suppression(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((512, 256)).astype(np.float32)
        x[:, 5] *= 25
        y = rht_forward(x)
        self.assertLess(np.max(np.abs(y)), 0.5 * np.max(np.abs(x)))


class TestUE4M3(unittest.TestCase):
    def test_table_properties(self):
        self.assertEqual(len(UE4M3_TABLE), 128)
        self.assertTrue(np.all(np.diff(UE4M3_TABLE) >= 0))
        self.assertEqual(float(UE4M3_TABLE[0]), 0.0)
        self.assertAlmostEqual(float(UE4M3_MAX), 480.0)
        self.assertAlmostEqual(float(UE4M3_TABLE[-1]), 480.0)
        self.assertAlmostEqual(float(UE4M3_TABLE[1]), 2 ** -9, places=7)

    def test_roundtrip_representable_values(self):
        codes = np.arange(128, dtype=np.uint8)
        np.testing.assert_array_equal(ue4m3_quantize(ue4m3_dequantize(codes)), codes)

    def test_nearest_and_ceil(self):
        v = np.array([0.3, 1.0, 2.7, 13.3, 100.0], dtype=np.float32)
        q = ue4m3_dequantize(ue4m3_quantize(v))
        # 最近邻：误差不超过相邻可表示间隔的一半
        for a, b in zip(v, q):
            i = int(np.searchsorted(UE4M3_TABLE, b))
            lo = UE4M3_TABLE[max(i - 1, 0)]
            hi = UE4M3_TABLE[min(i + 1, 127)]
            self.assertLessEqual(abs(a - b), max(b - lo, hi - b) / 2 + 1e-6)
        c = ue4m3_ceil(v)
        self.assertTrue(np.all(c >= v - 1e-6))


class TestNestedCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4)
        cls.w = rng.standard_normal((32, 512)).astype(np.float32)
        cls.w[:, 9] *= 15
        cls.codes = encode_nested(cls.w, use_rht=True)

    def test_bit_packing_roundtrip(self):
        bits = np.random.default_rng(5).integers(0, 2, size=(4, 256)).astype(np.uint8)
        p = pack_bits(bits)
        self.assertEqual(p.shape, (4, 32))
        np.testing.assert_array_equal(unpack_bits(p), bits)

    def test_mse_decreases_with_more_planes(self):
        mses = [float(np.mean((decode_nested(self.codes, k) - self.w) ** 2)) for k in range(1, 5)]
        for a, b in zip(mses[:-1], mses[1:]):
            self.assertLess(b, a)

    def test_prefix_planes_identical(self):
        # EQk 解码只依赖前 k 个平面：改动后面的平面不影响低档结果
        c = self.codes
        base = decode_blocks(c.scale_codes, c.inits, c.planes, 2)
        planes = [p.copy() for p in c.planes]
        planes[2] ^= 0xFF
        planes[3] ^= 0x5A
        np.testing.assert_array_equal(decode_blocks(c.scale_codes, c.inits, planes, 2), base)

    def test_files_prefix_and_layout(self):
        with tempfile.TemporaryDirectory() as d:
            paths = write_nested_files([self.codes], str(Path(d) / "t"))
            blobs = {k: Path(paths[k]).read_bytes() for k in range(1, 5)}
            n = self.codes.nblocks
            for k in range(1, 5):
                self.assertEqual(len(blobs[k]), n * TIER_BLOCK_BYTES[k])
            for k in range(1, 4):
                self.assertEqual(blobs[k + 1][:len(blobs[k])], blobs[k])
            self.assertEqual(blobs[4][:len(blobs[1])], blobs[1])
            for k in range(1, 5):
                parts = read_nested_file(paths[k], [self.codes], k)
                sc, inits, planes = parts[0]
                np.testing.assert_array_equal(decode_blocks(sc, inits, planes, k),
                                              decode_blocks(self.codes.scale_codes, self.codes.inits,
                                                            self.codes.planes, k))
            self.assertEqual(TIER_BLOCK_BYTES, {1: 35, 2: 68, 3: 101, 4: 134})

    def test_deterministic_encoding(self):
        c2 = encode_nested(self.w, use_rht=True)
        np.testing.assert_array_equal(c2.scale_codes, self.codes.scale_codes)
        for a, b in zip(c2.planes, self.codes.planes):
            np.testing.assert_array_equal(a, b)

    def test_rtn_baseline_runs(self):
        prev = None
        for b in (2, 3, 4):
            d = rtn_dequantize(rtn_quantize(self.w, b, use_rht=True))
            mse = float(np.mean((d - self.w) ** 2))
            if prev is not None:
                self.assertLess(mse, prev)
            prev = mse


class TestModelAndQAD(unittest.TestCase):
    def test_fidelity_identity(self):
        z = np.random.default_rng(6).standard_normal((10, 8)).astype(np.float32)
        f = fidelity(z, z)
        self.assertAlmostEqual(f["forward_kl"], 0.0, places=9)
        self.assertAlmostEqual(f["ear"], 1.0, places=9)
        self.assertEqual(f["top1_agreement"], 1.0)

    def test_qad_lite_row_scales_shape(self):
        params, centers = train_mlp(steps=50)
        params = inject_weight_outliers(params)
        rng = np.random.default_rng(7)
        x, _, _ = make_data(128, rng, centers=centers)
        qw = [decode_nested(encode_nested(p[0]), 2) for p in params]
        s = fit_row_scales_ls(params, qw, x)
        self.assertEqual([len(v) for v in s], [256, 256, 8])
        logits = forward(params, x, weights=qw, row_scales=s)
        self.assertEqual(logits.shape, (128, 8))
        self.assertTrue(np.all(np.isfinite(logits)))


if __name__ == "__main__":
    unittest.main()
