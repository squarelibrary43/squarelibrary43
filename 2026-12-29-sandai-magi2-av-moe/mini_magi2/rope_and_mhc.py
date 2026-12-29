"""Shared-time multimodal rotary embeddings and manifold hyper-connections."""
from __future__ import annotations

import numpy as np

from .config import AUDIO, TEXT, VIDEO


def softmax(x, axis=-1):
    x = np.asarray(x)
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def build_coordinates(video_times, latent_height, latent_width, audio_times,
                      num_text, align_time_axis=True, ref_video_times=None,
                      ref_audio_times=None):
    """Return coordinates in [text | video | video refs | audio | audio refs] order."""
    vt = np.asarray(video_times, dtype=np.float32)
    at = np.asarray(audio_times, dtype=np.float32)
    rv = np.zeros(0, np.float32) if ref_video_times is None else np.asarray(ref_video_times, np.float32)
    ra = np.zeros(0, np.float32) if ref_audio_times is None else np.asarray(ref_audio_times, np.float32)
    if not align_time_axis:
        # Ablation: each modality uses its own token index, with audio placed after
        # the video segment instead of sharing physical seconds.
        vt = np.arange(len(vt), dtype=np.float32)
        at = len(vt) + np.arange(len(at), dtype=np.float32)
        rv = np.arange(len(rv), dtype=np.float32)
        ra = np.arange(len(ra), dtype=np.float32)

    text = np.zeros((num_text, 3), np.float32)
    yy, xx = np.meshgrid(np.linspace(-1, 1, latent_height),
                         np.linspace(-1, 1, latent_width), indexing="ij")
    video = np.zeros((len(vt), latent_height * latent_width, 3), np.float32)
    video[..., 0] = vt[:, None]
    video[..., 1] = yy.ravel()
    video[..., 2] = xx.ravel()
    refv = np.zeros((len(rv), 3), np.float32)
    refv[:, 0] = rv
    audio = np.zeros((len(at), 3), np.float32)
    audio[:, 0] = at
    refa = np.zeros((len(ra), 3), np.float32)
    refa[:, 0] = ra
    coords = np.concatenate([text, video.reshape(-1, 3), refv, audio, refa]).astype(np.float32)
    modalities = np.concatenate([
        np.full(num_text, TEXT), np.full(video.shape[0] * video.shape[1] + len(rv), VIDEO),
        np.full(len(at) + len(ra), AUDIO),
    ]).astype(np.int64)
    return coords, modalities


class MultimodalRoPE:
    """Rotates pairs of head features on three axes: time, y, x."""

    def __init__(self, head_dim: int):
        if head_dim < 6 or head_dim % 2:
            raise ValueError("head_dim must be even and >= 6")
        self.head_dim = head_dim
        pairs = head_dim // 2
        nt = pairs - 2 * (pairs // 4)
        ns = pairs // 4
        remaining = pairs - nt - 2 * ns
        # Allocate any leftover pair to time.
        nt += remaining
        self.sections = (nt, ns, ns)
        freqs = []
        axes = []
        for axis, (n, lo, hi) in enumerate(((nt, 1.6, 5.0), (ns, 0.7, 1.8), (ns, 0.7, 1.8))):
            freqs.extend(np.linspace(lo, hi, n).tolist())
            axes.extend([axis] * n)
        self.frequencies = np.asarray(freqs, np.float32)
        self.axes = np.asarray(axes, np.int64)

    def angles(self, coords):
        coords = np.asarray(coords, dtype=np.float32)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("coords must have shape [tokens, 3]")
        return coords[:, self.axes] * self.frequencies

    def cache(self, coords):
        a = self.angles(coords)
        return np.cos(a)[:, None, :], np.sin(a)[:, None, :]

    def __call__(self, x, coords=None, cache=None):
        """Apply to x shaped [tokens, heads, head_dim]."""
        cos, sin = self.cache(coords) if cache is None else cache
        half = self.head_dim // 2
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(np.float32)


def sinkhorn_knopp(logits, iterations=20):
    """Project square logits to the Birkhoff polytope using log-domain Sinkhorn.

    Extreme logits converge more slowly than typical model logits.
    """
    a = np.asarray(logits, dtype=np.float64)
    if a.ndim < 2 or a.shape[-1] != a.shape[-2]:
        raise ValueError("Sinkhorn requires square matrices")
    if not np.all(np.isfinite(a)):
        raise ValueError("Sinkhorn logits must be finite")

    def lse(z, axis):
        m = np.max(z, axis=axis, keepdims=True)
        return m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))

    for _ in range(iterations):
        a = a - lse(a, -1)
        a = a - lse(a, -2)
    result = np.exp(a)

    return result


class HyperConnection:
    """Dynamic pre/post/residual mixing over multiple residual streams."""

    def __init__(self, rng, streams, hidden, constrained=True):
        self.streams = streams
        self.hidden = hidden
        self.constrained = constrained
        n = streams
        self.proj = (rng.standard_normal((n * hidden, 2 * n + n * n)) * 0.08 / np.sqrt(n * hidden)).astype(np.float32)
        base = np.full((n, n), -3.0, np.float32)
        np.fill_diagonal(base, 1.0)
        self.bias = np.zeros(2 * n + n * n, np.float32)
        self.bias[:n] = np.log(1 / (n - 1)) if n > 1 else 0
        self.bias[n:2 * n] = np.log(0.1 / 0.9)
        self.bias[2 * n:] = base.ravel()

    def pre(self, s):
        n = self.streams
        flat = rms_norm(s.reshape(len(s), -1))
        z = flat @ self.proj + self.bias
        pre = sigmoid(z[:, :n])
        post = 2 * sigmoid(z[:, n:2 * n])
        logits = z[:, 2 * n:].reshape(-1, n, n)
        if self.constrained:
            mix = sinkhorn_knopp(logits).astype(np.float32)
        else:
            # Unconstrained baseline: no doubly-stochastic projection.
            mix = np.eye(n, dtype=np.float32)[None] + 0.02 * (1.0 + np.tanh(logits))
        inp = np.einsum("tn,tnc->tc", pre, s, optimize=True)
        return inp.astype(np.float32), post.astype(np.float32), mix

    @staticmethod
    def post(s, out, post, mix):
        return (np.matmul(mix, s) + post[..., None] * out[:, None, :]).astype(np.float32)

    def parameters(self):
        return [self.proj, self.bias]
