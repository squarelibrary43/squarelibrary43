"""Deterministic procedural video and stereo audio latent codecs.

These codecs are analytical stand-ins for learned VAEs. They store scene controls
and coarse spatial colors; decoders synthesize crisp scenes from those latents.
"""
from __future__ import annotations

import hashlib
import math
import re
import wave
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .config import Grid

SCENES = ("orb", "wave", "starburst")
MOTIFS = ("rings", "stripes", "dots")

# Video channel map. Channels 0:12 contain 2x2 RGB subcells per 16x16 patch.
V_TIME, V_TEMPO = 12, 13
V_SCENE = slice(14, 17)
V_PRIMARY = slice(17, 20)
V_SECONDARY = slice(20, 23)
V_DIRECTION, V_PULSE, V_X, V_Y = 23, 24, 25, 26
V_VELOCITY = 27
V_MOTIF = slice(28, 31)
V_IMAGE_BLEND = 32
V_PHASE = 33
V_DURATION = 34
V_REFERENCE = 35

# Audio channel map.
A_TIME, A_TEMPO, A_PULSE, A_PAN, A_VELOCITY = range(5)
A_SCENE = slice(5, 8)
A_FREQ = 8
A_HARMONICS = slice(9, 17)
A_INTENSITY = 17
A_CENTROID = 18
A_REFERENCE = 21
A_LEFT = 19
A_RIGHT = 20

TIMBRES = {
    "synth": [1.0, 0.55, 0.38, 0.24, 0.16, 0.10, 0.07, 0.05],
    "bell": [1.0, 0.18, 0.12, 0.65, 0.08, 0.35, 0.04, 0.25],
    "bass": [1.0, 0.28, 0.10, 0.05, 0.02, 0.01, 0.0, 0.0],
    "bright": [0.65, 0.75, 0.65, 0.55, 0.45, 0.35, 0.28, 0.20],
    "warm": [1.0, 0.40, 0.18, 0.08, 0.04, 0.02, 0.01, 0.0],
}

PALETTES = [
    (("cyan", "turquoise", "青", "蓝绿"), (0.05, 0.90, 1.00), (0.30, 0.25, 1.00)),
    (("magenta", "pink", "粉", "洋红"), (1.00, 0.15, 0.72), (0.35, 0.25, 1.00)),
    (("purple", "violet", "紫"), (0.65, 0.25, 1.00), (0.10, 0.85, 1.00)),
    (("red", "crimson", "红", "紅"), (1.00, 0.15, 0.18), (1.00, 0.55, 0.10)),
    (("orange", "fire", "橙", "火焰"), (1.00, 0.43, 0.06), (1.00, 0.12, 0.35)),
    (("gold", "golden", "yellow", "金", "黄"), (1.00, 0.80, 0.12), (1.00, 0.30, 0.12)),
    (("green", "emerald", "绿", "綠"), (0.12, 1.00, 0.45), (0.05, 0.65, 0.85)),
    (("blue", "蓝", "藍"), (0.12, 0.42, 1.00), (0.10, 0.95, 0.90)),
]


def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")


def has(prompt: str, *words: str) -> bool:
    for w in words:
        if w.isascii():
            if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?:s|es|ed|ing)?(?![a-z0-9])", prompt):
                return True
        elif w in prompt:
            return True
    return False


@dataclass
class Scene:
    kind: str = "orb"
    primary: list = field(default_factory=lambda: [0.05, 0.90, 1.00])
    secondary: list = field(default_factory=lambda: [0.95, 0.18, 0.70])
    tempo: float = 2.0  # beats per second
    direction: float = 1.0
    timbre: str = "synth"
    frequency: float = 220.0
    harmonics: list = field(default_factory=lambda: list(TIMBRES["synth"]))
    motif: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    reference: float = 0.0
    phase: float = 0.0

    def to_dict(self):
        return dict(vars(self))


def parse_prompt(prompt: str) -> Scene:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    p = prompt.lower()
    s = Scene()
    if has(p, "starburst", "star", "burst", "explosion", "explode", "firework", "nova", "星", "爆炸", "烟花"):
        s.kind = "starburst"
        s.primary, s.secondary = [1.0, 0.72, 0.15], [1.0, 0.18, 0.55]
        s.timbre = "bell"
        s.frequency = 196.0
    elif has(p, "wave", "ripple", "ocean", "harmonic", "aurora", "波", "浪", "涟漪", "极光"):
        s.kind = "wave"
        s.primary, s.secondary = [0.25, 0.45, 1.0], [0.10, 0.95, 0.75]
        s.timbre = "warm"
        s.frequency = 261.63
    for words, primary, secondary in PALETTES:
        if has(p, *words):
            s.primary, s.secondary = list(primary), list(secondary)
            break
    if has(p, "slow", "calm", "gentle", "relaxed", "慢", "缓慢", "平静"):
        s.tempo = 1.0
    if has(p, "fast", "quick", "rapid", "energetic", "快", "快速", "高速"):
        s.tempo = 3.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*bpm", p)
    if m:
        s.tempo = float(np.clip(float(m.group(1)) / 60.0, 0.5, 6.0))
    if (re.search(r"right\s*(?:-|to|->|→)+\s*left", p)
            or has(p, "leftward", "从右到左", "向左")):
        s.direction = -1.0
    elif has(p, "center", "centre", "centered", "stationary", "居中", "中央"):
        s.direction = 0.0
    for name, aliases in {
        "bell": ("bell", "chime", "钟", "铃"),
        "bass": ("bass", "deep", "低音", "低沉"),
        "synth": ("synth", "electronic", "合成器"),
        "bright": ("bright", "shimmer", "明亮"),
        "warm": ("warm", "soft", "温暖", "柔和"),
    }.items():
        if has(p, *aliases):
            s.timbre = name
    s.harmonics = list(TIMBRES[s.timbre])
    if s.timbre == "bass":
        s.frequency = 110.0
    s.phase = float((stable_hash(p) % 1000) / 1000.0)
    return s


def text_tokens(prompt: str, dim: int = 256, max_tokens: int = 12) -> np.ndarray:
    """Deterministic hashed lexical embeddings; no downloaded text encoder."""
    words = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", prompt.lower())
    if not words:
        words = [prompt or "empty"]
    if len(words) > max_tokens:
        idx = np.linspace(0, len(words) - 1, max_tokens).round().astype(int)
        words = [words[i] for i in idx]
    out = np.zeros((len(words), dim), np.float32)
    for i, w in enumerate(words):
        rng = np.random.default_rng(stable_hash(w))
        out[i] = rng.standard_normal(dim)
    return out


def load_image(image, width, height) -> np.ndarray:
    if isinstance(image, Image.Image):
        im = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        im = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    else:
        with Image.open(image) as src:
            im = src.convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8).copy()


def analyze_image(image: np.ndarray) -> dict:
    """Extract two salient colors and a coarse geometric motif from pixels."""
    a = np.asarray(image, np.float32) / 255.0
    hsv = np.asarray(Image.fromarray(np.asarray(image, np.uint8)).convert("HSV"), np.float32) / 255.0
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    weights = sat * val ** 2
    pixels = a.reshape(-1, 3)
    if weights.sum() < 1e-5:
        lum = a.mean(axis=-1).ravel()
        c1 = pixels[np.argmax(lum)]
        primary = np.clip(c1, 0.25, 1.0)
        secondary = primary[::-1].copy()
    else:
        hist, _ = np.histogram(h, bins=24, range=(0, 1), weights=weights)
        smooth = hist + 0.5 * np.roll(hist, 1) + 0.5 * np.roll(hist, -1)
        b1 = int(np.argmax(smooth))

        def color(b):
            center = (b + 0.5) / 24
            dist = np.abs(h - center)
            dist = np.minimum(dist, 1 - dist)
            w = weights * (dist < 1.6 / 24)
            col = (a * w[..., None]).sum(axis=(0, 1)) / max(float(w.sum()), 1e-8)
            return np.clip(col / max(float(col.max()), 1e-6), 0, 1)

        primary = color(b1)
        masked = smooth.copy()
        for d in range(-3, 4):
            masked[(b1 + d) % 24] = 0
        b2 = int(np.argmax(masked))
        secondary = color(b2) if masked[b2] > 0.05 * smooth[b1] else np.clip(primary * 0.65 + 0.35, 0, 1)

    gray = a.mean(axis=-1)
    gy, gx = np.gradient(gray)
    ex, ey = float(np.mean(np.abs(gx))), float(np.mean(np.abs(gy)))
    anisotropy = abs(ex - ey) / (ex + ey + 1e-6)
    # Spectral distribution separates periodic stripes, radial rings and compact dots.
    small = np.asarray(Image.fromarray(np.asarray(image, np.uint8)).convert("L").resize((64, 64)), np.float32) / 255
    spec = np.abs(np.fft.rfft2(small - small.mean())) ** 2
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.rfftfreq(64)[None, :]
    total = float(spec.sum()) + 1e-8
    diagonal = float(spec[(np.abs(fx) > 0.04) & (np.abs(fy) > 0.04)].sum()) / total
    bright = (gray > max(0.3, float(gray.mean() + gray.std()))).astype(np.float32)
    occupancy = float(bright.mean())
    scores = np.array([
        0.35 + diagonal * 1.5,
        0.15 + 2.5 * anisotropy + 0.5 * (1 - diagonal),
        0.20 + max(0.0, 0.20 - occupancy) * 3.0,
    ])
    motif = int(np.argmax(scores))
    one = [0.0, 0.0, 0.0]
    one[motif] = 1.0
    return {"primary": primary.astype(float).tolist(),
            "secondary": np.asarray(secondary, float).tolist(),
            "motif": one, "motif_name": MOTIFS[motif]}


def read_wav(path) -> tuple[np.ndarray, int]:
    """Read PCM WAV and return float32 stereo samples in [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        channels, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if n == 0:
        raise ValueError("WAV file is empty")
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    x = x.reshape(-1, channels)
    if channels == 1:
        x = np.repeat(x, 2, axis=1)
    elif channels > 2:
        x = x[:, :2]
    return np.ascontiguousarray(x, dtype=np.float32), int(rate)


def write_wav(path, audio, sample_rate=44100):
    a = np.asarray(audio, np.float32)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Audio must have shape [samples, 2]")
    if not np.all(np.isfinite(a)):
        raise ValueError("Audio contains non-finite samples")
    pcm = np.round(np.clip(a, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def resample_audio(audio, source_rate, target_rate=44100):
    a = np.asarray(audio, np.float32)
    if source_rate == target_rate:
        return a.copy()
    n = max(1, int(round(len(a) / source_rate * target_rate)))
    old = np.arange(len(a)) / source_rate
    new = np.arange(n) / target_rate
    return np.stack([np.interp(new, old, a[:, c]) for c in range(2)], axis=1).astype(np.float32)


def analyze_audio(audio, rate=44100, fallback_tempo=2.0) -> dict:
    a = resample_audio(audio, rate, 44100)
    rate = 44100
    mono = a.mean(axis=1)
    # Avoid cancellation for anti-phase stereo.
    if np.mean(mono ** 2) < 0.1 * np.mean(a ** 2):
        mono = a[:, 0]
    hop = 441  # 10 ms
    n = len(mono) // hop
    if n >= 4:
        env = np.sqrt(np.mean(mono[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    else:
        env = np.array([float(np.sqrt(np.mean(mono ** 2)))], np.float32)
    onset = np.maximum(np.diff(env, prepend=0), 0)
    tempo = float(fallback_tempo)
    detected = False
    if len(onset) > 30 and float(onset.max()) > 1e-5:
        z = onset - onset.mean()
        ac = np.correlate(z, z, mode="full")[len(z) - 1:]
        lo, hi = 16, min(200, len(ac) - 1)
        candidates = [i for i in range(lo, hi + 1)
                      if i > 0 and i + 1 < len(ac) and ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1]]
        if candidates and ac[0] > 1e-12:
            best = max(candidates, key=lambda i: ac[i])
            if ac[best] > 0.15 * ac[0]:
                # Prefer a shorter periodic lag when it is nearly as strong.
                for div in (4, 3, 2):
                    j = int(round(best / div))
                    local = [k for k in candidates if abs(k - j) <= 1]
                    if local:
                        k = max(local, key=lambda q: ac[q])
                        if ac[k] > 0.75 * ac[best]:
                            best = k
                            break
                tempo = 100.0 / best
                detected = True

    size = min(len(mono), rate * 4)
    segment = mono[:size]
    nfft = 1 << int(math.ceil(math.log2(max(2, size))))
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(size), n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / rate)
    centroid = float((spectrum * freqs).sum() / max(float(spectrum.sum()), 1e-12))

    # Search fundamental using harmonic sum; slight preference for lower candidates
    # is avoided by selecting the strongest consistent harmonic series.
    candidates_f = np.geomspace(65, 880, 420)
    score = np.zeros_like(candidates_f)
    for k in range(1, 6):
        vals = np.interp(candidates_f * k, freqs, spectrum)
        score += vals / np.sqrt(k)
    f0 = float(candidates_f[np.argmax(score)])
    # Refine to nearest strong spectral peak around the estimate.
    band = np.flatnonzero((freqs >= f0 * 0.97) & (freqs <= f0 * 1.03))
    if len(band):
        f0 = float(freqs[band[np.argmax(spectrum[band])]])

    harmonics = []
    for k in range(1, 9):
        fc = f0 * k
        tol = max(8.0, fc * 0.025)
        mask = (freqs >= fc - tol) & (freqs <= fc + tol)
        harmonics.append(float(spectrum[mask].max()) if np.any(mask) else 0.0)
    hv = np.asarray(harmonics, np.float32)
    if hv.max() > 1e-10:
        hv /= hv.max()
    else:
        hv = np.asarray(TIMBRES["synth"], np.float32)
    left = float(np.sqrt(np.mean(a[:, 0] ** 2)))
    right = float(np.sqrt(np.mean(a[:, 1] ** 2)))
    balance = (right - left) / (right + left + 1e-8)
    return {"tempo": float(tempo), "tempo_detected": detected, "frequency": f0,
            "harmonics": hv.astype(float).tolist(), "centroid": centroid,
            "balance": float(balance), "rms": float(np.sqrt(np.mean(a ** 2)))}


def dynamics(scene_like: dict | Scene, t):
    get = (lambda k: getattr(scene_like, k)) if isinstance(scene_like, Scene) else scene_like.__getitem__
    t = np.asarray(t, dtype=np.float32)
    tempo = np.asarray(get("tempo"), np.float32)
    direction = np.asarray(get("direction"), np.float32)
    beats = np.maximum(t, 0) * tempo
    frac = beats - np.floor(beats + 1e-6)
    frac = np.maximum(frac, 0)
    since = frac / np.maximum(tempo, 0.1)
    until = (1 - frac) / np.maximum(tempo, 0.1)
    pulse = np.exp(-since / 0.11)
    omega = np.pi * np.clip(tempo * 0.45, 0.6, 1.8)
    pan = direction * np.sin(omega * t)
    velocity = direction * omega * np.cos(omega * t)
    height = 4 * frac * (1 - frac)
    x = 0.5 + 0.32 * pan
    y = 0.76 - 0.52 * height
    return {"pulse": pulse.astype(np.float32), "pan": np.asarray(pan, np.float32),
            "velocity": np.asarray(velocity, np.float32), "x": np.asarray(x, np.float32),
            "y": np.asarray(y, np.float32), "since": since, "until": until,
            "frac": frac, "beats": beats}


def latent_times(grid: Grid, audio_latent_fps=25.0):
    video = np.arange(grid.latent_frames, dtype=np.float32) * 4 / grid.fps
    audio = np.minimum(np.arange(grid.audio_frames, dtype=np.float32) / audio_latent_fps,
                       (grid.frames - 1) / grid.fps)
    # Strictly increasing timestamps are useful for interpolation.
    if len(audio) > 1:
        audio = np.linspace(0, (grid.frames - 1) / grid.fps, grid.audio_frames).astype(np.float32)
    return video.astype(np.float32), audio


def psnr(a, b):
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    if mse == 0:
        return 99.0  # finite sentinel reported for identical images; see JSON exact flag
    return float(10 * np.log10(255.0 ** 2 / mse))


class VideoCodec:
    """Spatial x16, temporal x4 codec with fast and multi-pass decoders."""

    def __init__(self):
        self.spatial_stride = 16
        self.temporal_stride = 4
        self.channels = 48

    @staticmethod
    def pack_colors(frames):
        a = np.asarray(frames, np.float32) / 127.5 - 1
        t, h, w, _ = a.shape
        if h % 16 or w % 16:
            raise ValueError("Video dimensions must be multiples of 16")
        # Average each 8x8 subcell: 2 x 2 subcells within each 16 x 16 patch.
        b = a.reshape(t, h // 16, 2, 8, w // 16, 2, 8, 3).mean(axis=(3, 6))
        return b.transpose(0, 1, 3, 2, 4, 5).reshape(t, h // 16, w // 16, 12).astype(np.float32)

    @staticmethod
    def unpack_colors(latent, smooth=True):
        z = np.asarray(latent, np.float32)
        single = z.ndim == 3
        if single:
            z = z[None]
        t, h, w, _ = z.shape
        b = z[..., :12].reshape(t, h, w, 2, 2, 3).transpose(0, 1, 3, 2, 4, 5)
        b = b.reshape(t, h * 2, w * 2, 3)
        u = np.clip((b + 1) * 127.5, 0, 255)
        out = []
        for f in u:
            im = Image.fromarray(np.round(f).astype(np.uint8))
            im = im.resize((w * 16, h * 16), Image.Resampling.BILINEAR if smooth else Image.Resampling.NEAREST)
            out.append(np.asarray(im, np.float32))
        result = np.stack(out)
        return result[0] if single else result

    def encode(self, frames, scene: Scene | None = None, fps=25.0):
        """Encode arbitrary RGB frames into coarse colors and scene controls."""
        f = np.asarray(frames, np.uint8)
        if f.ndim != 4 or f.shape[-1] != 3:
            raise ValueError("frames must be [N, H, W, 3]")
        if (len(f) - 1) % 4:
            raise ValueError("Frame count must be 1 + 4k")
        z = np.zeros((1 + (len(f) - 1) // 4, f.shape[1] // 16, f.shape[2] // 16, 48), np.float32)
        z[..., :12] = self.pack_colors(f[::4])
        if scene is not None:
            g = Grid(f.shape[2], f.shape[1], float(fps), len(f), z.shape[2], z.shape[1],
                     len(z), 2, 0)
            controls = self.from_scene(scene, g, include_colors=False)
            z[..., 12:] = controls[..., 12:]
        return z

    def from_scene(self, scene: Scene, grid: Grid, image=None, include_colors=True):
        vt, _ = latent_times(grid)
        d = dynamics(scene, vt)
        z = np.zeros((grid.latent_frames, grid.latent_height, grid.latent_width, 48), np.float32)
        ctrl = np.zeros((grid.latent_frames, 48), np.float32)
        ctrl[:, V_TIME] = vt
        ctrl[:, V_TEMPO] = scene.tempo
        ctrl[:, 14 + SCENES.index(scene.kind)] = 1
        ctrl[:, V_PRIMARY] = scene.primary
        ctrl[:, V_SECONDARY] = scene.secondary
        ctrl[:, V_DIRECTION] = scene.direction
        ctrl[:, V_PULSE] = d["pulse"]
        ctrl[:, V_X] = np.broadcast_to(d["x"], vt.shape)
        ctrl[:, V_Y] = np.broadcast_to(d["y"], vt.shape)
        ctrl[:, V_VELOCITY] = d["velocity"]
        ctrl[:, V_MOTIF] = scene.motif
        ctrl[:, V_PHASE] = scene.phase
        ctrl[:, V_DURATION] = max((grid.frames - 1) / grid.fps, 1e-3)
        ctrl[:, V_REFERENCE] = scene.reference
        if image is not None:
            transition = min(0.48, max(0.16, 0.6 * (grid.frames - 1) / grid.fps))
            u = np.clip(vt / transition, 0, 1)
            ctrl[:, V_IMAGE_BLEND] = 1 - u * u * (3 - 2 * u)
        z[..., 12:] = ctrl[:, None, None, 12:]
        if include_colors:
            # Store coarse visual content for every latent anchor.
            coarse = self._render_controls(ctrl, grid.width, grid.height, decoder="turbo")
            z[..., :12] = self.pack_colors(coarse)
        if image is not None:
            z[0, ..., :12] = self.pack_colors(np.asarray(image)[None])[0]
        return z

    def first_frame_residual(self, image, latent):
        return np.asarray(image, np.float32) - self.unpack_colors(latent[0])

    def decode(self, latents, grid: Grid, decoder="turbo", image_residual=None):
        if decoder not in ("turbo", "standard"):
            raise ValueError("decoder must be turbo or standard")
        z = np.asarray(latents, np.float32)
        expected = (grid.latent_frames, grid.latent_height, grid.latent_width, 48)
        if z.shape != expected:
            raise ValueError(f"Expected video latents {expected}, got {z.shape}")
        ctrl = z.mean(axis=(1, 2))
        frame_t = np.arange(grid.frames, dtype=np.float32) / grid.fps
        anchor = np.arange(grid.latent_frames, dtype=np.float32) * 4 / grid.fps
        up = np.empty((grid.frames, 48), np.float32)
        for ch in range(48):
            up[:, ch] = np.interp(frame_t, anchor, ctrl[:, ch])
        # Coarse spatial colors are not needed for procedural rendering.
        frames = self._render_controls(up, grid.width, grid.height, decoder=decoder).astype(np.float32)
        if image_residual is not None:
            initial = self.unpack_colors(z[0]) + image_residual
            transition = min(0.48, max(0.16, 0.6 * (grid.frames - 1) / grid.fps))
            # Blend weights come from the initial latent and normalized time.
            start = float(np.clip(ctrl[0, V_IMAGE_BLEND], 0, 1))
            for i in range(grid.frames):
                u = np.clip(frame_t[i] / transition, 0, 1)
                alpha = start * (1 - u * u * (3 - 2 * u))
                if decoder == "turbo":
                    frames[i] = alpha * initial + (1 - alpha) * frames[i]
                else:
                    # Use the encoded transition curve between latent anchors.
                    a2 = float(np.clip(up[i, V_IMAGE_BLEND], 0, 1))
                    if 0 < i and frame_t[i] < transition:
                        a2 = 0.5 * (a2 + alpha)
                    frames[i] = a2 * initial + (1 - a2) * frames[i]
            if start > 0.999:
                frames[0] = initial
        return np.clip(np.rint(frames), 0, 255).astype(np.uint8)

    def _render_controls(self, ctrl, width, height, decoder="turbo"):
        out = np.empty((len(ctrl), height, width, 3), np.uint8)
        standard = decoder == "standard"
        scale = 2 if standard else 1
        W, H = width * scale, height * scale
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        X = (xx + 0.5) / W
        Y = (yy + 0.5) / H
        aspect = W / H
        XA = (X - 0.5) * aspect + 0.5
        for i, c in enumerate(ctrl):
            t = float(c[V_TIME])
            tempo = float(np.clip(c[V_TEMPO], 0.25, 10))
            direction = float(c[V_DIRECTION])
            p = np.clip(c[V_PRIMARY], 0, 1)
            q = np.clip(c[V_SECONDARY], 0, 1)
            phase = float(c[V_PHASE])
            kind = int(np.argmax(c[V_SCENE]))
            d = dynamics({"tempo": tempo, "direction": direction}, t)
            pulse = float(d["pulse"])
            pan = float(d["pan"])
            cx = 0.5 + 0.32 * pan
            since = float(d["since"])
            beats = float(d["beats"])

            bg = (0.025 + 0.055 * (1 - Y))[..., None] * np.array([0.45, 0.55, 1.0], np.float32)
            bg += (0.018 + 0.035 * pulse) * q * (0.3 + 0.7 * Y)[..., None]
            img = bg.copy()

            # Sparse deterministic background stars.
            star_grid = np.sin((np.floor(X * width) * 12.9898 + np.floor(Y * height) * 78.233)) * 43758.5453
            star = (star_grid - np.floor(star_grid)) > 0.987
            img += star[..., None] * (0.18 + 0.12 * np.sin(t * 5 + X * 20))[..., None] * np.array([0.6, 0.7, 1.0])

            ax = lambda x: (x - 0.5) * aspect + 0.5

            if kind == 0:
                cy = float(d["y"])
                dx, dy = XA - ax(cx), Y - cy
                r = np.sqrt(dx * dx + dy * dy)
                squash = pulse
                rx, ry = 0.115 * (1 + 0.28 * squash), 0.115 * (1 - 0.22 * squash)
                # Keep the flattened orb resting on the floor.
                cy = 0.875 - ry - (0.76 - float(d["y"]))
                dy = Y - cy
                body_r = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
                edge = 1.5 / H / 0.115
                body = np.clip((1 - body_r) / edge + 0.5, 0, 1)
                r = np.sqrt(dx * dx + dy * dy)

                floor = np.exp(-((Y - 0.88) / (1.2 / height)) ** 2)
                img += floor[..., None] * q * 0.8
                below = Y > 0.88
                depth = np.maximum(Y - 0.88, 0)
                gridlines = np.exp(-(np.sin((X - 0.5) * np.pi * 12 / (0.35 + depth * 5)) / 0.07) ** 2)
                img += (below * gridlines * 0.13)[..., None] * q

                # Expanding impact ripples at the floor.
                impact_prev = math.floor(beats + 1e-6) / tempo
                ip = float(dynamics({"tempo": tempo, "direction": direction}, impact_prev)["pan"])
                ix = ax(0.5 + 0.32 * ip)
                ring_r = np.sqrt((XA - ix) ** 2 + ((Y - 0.88) * 4.0) ** 2)
                radius = 0.04 + since * 1.25
                ring = np.exp(-((ring_r - radius) / 0.012) ** 2) * np.exp(-since / 0.24)
                img += ring[..., None] * p * 1.2

                for j in range(1, 7):
                    tt = t - j * 0.025
                    if tt < 0:
                        continue
                    td = dynamics({"tempo": tempo, "direction": direction}, tt)
                    tx = ax(0.5 + 0.32 * float(td["pan"]))
                    ty = 0.875 - 0.115 - (0.76 - float(td["y"]))
                    tr = (XA - tx) ** 2 + (Y - ty) ** 2
                    img += (np.exp(-tr / (0.0045 * (1 - j / 10))) * (0.32 * (1 - j / 7)))[..., None] * q

                halo = np.exp(-r / 0.075) * (0.55 + 0.45 * pulse)
                img += halo[..., None] * p
                shade = np.clip(0.5 + 0.5 * (-dx / rx * 0.4 - dy / ry * 0.6), 0, 1)
                sphere = (q[None, None] * (1 - shade[..., None]) + p[None, None] * shade[..., None])
                spec = np.exp(-(((dx + rx * 0.32) / (rx * 0.30)) ** 2 + ((dy + ry * 0.35) / (ry * 0.30)) ** 2))
                sphere = sphere * (0.65 + 0.5 * (1 - np.clip(body_r, 0, 1)[..., None])) + spec[..., None] * 0.85
                img = img * (1 - body[..., None]) + sphere * body[..., None]

            elif kind == 1:
                cx1 = ax(0.5 + 0.18 * pan)
                r1 = np.sqrt((XA - cx1) ** 2 + (Y - 0.5) ** 2)
                r2 = np.sqrt((XA - ax(0.5 - 0.25 * pan)) ** 2 + (Y - 0.48) ** 2)
                w1 = np.sin(2 * np.pi * (r1 * 5.0 - beats * 0.65))
                w2 = np.sin(2 * np.pi * (r2 * 4.0 - beats * 0.45) + phase * 6.28)
                w3 = np.sin(2 * np.pi * (X * 2.0 + Y * 1.5 - beats * 0.3))
                field = (w1 + 0.65 * w2 + 0.35 * w3) / 2
                ridge = np.exp(-((1 - np.abs(field)) / 0.16) ** 2) * 0.25
                light = np.clip((field + 1) / 2, 0, 1) ** 2
                img += (light * (0.45 + 0.50 * pulse))[..., None] * p
                img += (ridge + 0.22 * np.clip(w2, 0, 1) ** 4)[..., None] * q
                for k in range(3):
                    curve = 0.5 + 0.23 * np.sin(2 * np.pi * (X * (1.2 + 0.25 * k) - direction * beats * 0.25) + k * 2.1)
                    line = np.exp(-((Y - curve) / (1.4 / height)) ** 2)
                    img += line[..., None] * (p if k % 2 == 0 else q) * (0.6 + 0.4 * pulse)
                core = np.exp(-(r1 / 0.09) ** 2) * (0.5 + 0.8 * pulse)
                img += core[..., None] * (0.6 * p + 0.4)

            else:
                sx = ax(0.5 + 0.16 * pan)
                dx, dy = XA - sx, Y - 0.5
                r = np.sqrt(dx * dx + dy * dy) + 1e-6
                theta = np.arctan2(dy, dx)
                rays = np.abs(np.cos(6 * (theta + direction * t * 0.6 + phase))) ** 12
                rays2 = np.abs(np.cos(8 * (theta - t * 0.4))) ** 20
                reach = 0.25 + 0.48 * np.exp(-since / 0.28)
                attenuation = np.exp(-r / reach)
                img += (rays * attenuation * (0.55 + 0.65 * pulse))[..., None] * p
                img += (rays2 * attenuation * 0.65)[..., None] * q
                for k in range(3):
                    age = since + k / tempo
                    rr = 0.035 + age * 0.72
                    ring = np.exp(-((r - rr) / (0.009 + 0.4 / height)) ** 2) * np.exp(-age / 0.55)
                    img += ring[..., None] * (p if k != 1 else q) * 1.1
                for j in range(24):
                    angle = j * 2 * np.pi / 24 + phase * 3
                    dist = 0.06 + since * (0.65 + 0.3 * ((j * 7) % 5) / 5)
                    px, py = dist * np.cos(angle), dist * np.sin(angle)
                    # Local bounding evaluation is unnecessary at these small sizes.
                    particle = np.exp(-((dx - px) ** 2 + (dy - py) ** 2) / (2.2 / (height * height)))
                    img += (particle * np.exp(-since / 0.38))[..., None] * (0.5 * p + 0.5)
                core = np.exp(-(r / (0.045 + 0.055 * pulse)) ** 2)
                img += core[..., None] * (0.5 + 0.7 * p + 0.4 * pulse)

            ref = float(np.clip(c[V_REFERENCE], 0, 1))
            if ref > 0.01:
                motif = int(np.argmax(c[V_MOTIF]))
                border = np.clip((np.abs(X - 0.5) * 2) ** 3 + (np.abs(Y - 0.5) * 2) ** 3, 0, 1)
                if motif == 0:
                    rr = np.sqrt(((X - 0.5) * aspect) ** 2 + (Y - 0.5) ** 2)
                    pattern = (0.5 + 0.5 * np.cos(2 * np.pi * (rr * 12 - beats * 0.4))) ** 8
                elif motif == 1:
                    pattern = (0.5 + 0.5 * np.cos(2 * np.pi * (X * 14 + direction * beats * 0.2))) ** 8
                else:
                    gx = 0.5 + 0.5 * np.cos(2 * np.pi * X * 12)
                    gy = 0.5 + 0.5 * np.cos(2 * np.pi * (Y * 8 + beats * 0.15))
                    pattern = (gx * gy) ** 6
                img += (ref * 0.32 * pattern * (0.25 + 0.75 * border))[..., None] * q

            img = 1 - np.exp(-np.maximum(img, 0) * 1.65)
            if standard:
                # Additional low-resolution bloom pass followed by antialiased downsample.
                small = img.reshape(H // 4, 4, W // 4, 4, 3).mean(axis=(1, 3)) if H % 4 == 0 and W % 4 == 0 else img
                from PIL import ImageFilter
                bloom_im = Image.fromarray(np.uint8(np.clip(small, 0, 1) * 255))
                bloom_im = bloom_im.filter(ImageFilter.GaussianBlur(radius=1.5)).resize((W, H), Image.Resampling.BILINEAR)
                bloom = np.asarray(bloom_im, np.float32) / 255
                img = 1 - (1 - img) * (1 - 0.22 * bloom)
                sharp = np.clip(img + 0.12 * (img - bloom), 0, 1)
                im = Image.fromarray(np.uint8(np.rint(sharp * 255)))
                out[i] = np.asarray(im.resize((width, height), Image.Resampling.LANCZOS))
            else:
                out[i] = np.uint8(np.rint(np.clip(img, 0, 1) * 255))
        return out


class AudioCodec:
    """Parametric stereo codec operating on 64-dimensional normalized latents."""

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        mean = np.zeros(64, np.float32)
        std = np.full(64, 0.5, np.float32)
        mean[A_TIME] = 0.5
        mean[A_TEMPO] = 2.0
        std[A_TEMPO] = 1.0
        mean[A_FREQ] = 0.5
        mean[A_HARMONICS] = 0.25
        mean[A_INTENSITY] = 0.5
        self.audio_latent_stats = {"mean": mean, "std": std}

    def normalize(self, x):
        s = self.audio_latent_stats
        return ((np.asarray(x, np.float32) - s["mean"]) / s["std"]).astype(np.float32)

    def denormalize(self, z):
        s = self.audio_latent_stats
        return (np.asarray(z, np.float32) * s["std"] + s["mean"]).astype(np.float32)

    def from_scene(self, scene: Scene, grid: Grid, times):
        t = np.asarray(times, np.float32)
        d = dynamics(scene, t)
        z = np.zeros((len(t), 64), np.float32)
        z[:, A_TIME] = t
        z[:, A_TEMPO] = scene.tempo
        z[:, A_PULSE] = d["pulse"]
        z[:, A_PAN] = d["pan"]
        z[:, A_VELOCITY] = d["velocity"]
        z[:, 5 + SCENES.index(scene.kind)] = 1
        z[:, A_FREQ] = scene.frequency / 440.0
        z[:, A_HARMONICS] = scene.harmonics
        z[:, A_INTENSITY] = 0.8
        z[:, A_REFERENCE] = 1.0 if scene.timbre == "reference" else 0.0
        h = np.asarray(scene.harmonics, np.float32)
        z[:, A_CENTROID] = float(np.sum(h * np.arange(1, 9)) / max(float(h.sum()), 1e-8)) / 8
        angle = (z[:, A_PAN] + 1) * np.pi / 4
        z[:, A_LEFT] = z[:, A_PULSE] * np.cos(angle)
        z[:, A_RIGHT] = z[:, A_PULSE] * np.sin(angle)
        return self.normalize(z)

    def encode(self, audio, times=None, sample_rate=None):
        """Lossy analysis of a real waveform into normalized parametric latents."""
        rate = sample_rate or self.sample_rate
        a = resample_audio(audio, rate, self.sample_rate)
        rate = self.sample_rate
        info = analyze_audio(a, rate)
        if times is None:
            times = np.arange(0, len(a) / rate + 1e-9, 0.04, dtype=np.float32)
        times = np.asarray(times, np.float32)
        z = np.zeros((len(times), 64), np.float32)
        for i, t in enumerate(times):
            lo = max(0, int((t - 0.02) * rate))
            hi = min(len(a), max(lo + 1, int((t + 0.02) * rate)))
            w = a[min(lo, len(a) - 1):hi]
            l, r = np.sqrt(np.mean(w * w, axis=0) + 1e-12)
            z[i, A_TIME] = t
            z[i, A_PULSE] = min(1.0, float((l + r) / 2) * 3)
            z[i, A_PAN] = (r - l) / (r + l + 1e-8)
            z[i, A_LEFT], z[i, A_RIGHT] = l, r
        z[:, A_TEMPO] = info["tempo"]
        z[:, 5] = 1
        z[:, A_FREQ] = info["frequency"] / 440
        z[:, A_HARMONICS] = info["harmonics"]
        z[:, A_INTENSITY] = min(1.0, info["rms"] * 3)
        z[:, A_CENTROID] = info["centroid"] / 8000
        return self.normalize(z)

    def decode(self, normalized, grid: Grid):
        z = self.denormalize(normalized)
        if z.shape != (grid.audio_frames, 64):
            raise ValueError(f"Expected audio latents {(grid.audio_frames, 64)}, got {z.shape}")
        _, anchors = latent_times(grid)
        rate = self.sample_rate
        t = np.arange(grid.audio_samples, dtype=np.float64) / rate

        def interp(ch):
            return np.interp(t, anchors, z[:, ch])

        # Recover continuous timing from latent time, preserving shifts in the audio stream.
        at = interp(A_TIME)
        # Extend beyond the final anchor to fill the last video frame's duration.
        end = anchors[-1]
        at = np.where(t > end, z[-1, A_TIME] + (t - end), at)
        tempo = np.maximum(interp(A_TEMPO), 0.25)
        mean_tempo = float(np.mean(z[:, A_TEMPO]))
        mean_tempo = float(np.clip(mean_tempo, 0.25, 10))
        beats = np.maximum(at, 0) * tempo
        since = (beats - np.floor(beats + 1e-7)) / tempo
        pulse = np.exp(-since / 0.11)
        pan = np.clip(interp(A_PAN), -1, 1)
        vel = interp(A_VELOCITY)
        weights = np.maximum(z[:, A_SCENE].mean(axis=0), 0)
        kind = int(np.argmax(weights))
        base = np.clip(interp(A_FREQ) * 440, 40, 1500)
        doppler = 3.0 / (3.0 - 0.18 * np.clip(vel, -5, 5))
        harmonics = np.maximum(z[:, A_HARMONICS].mean(axis=0), 0)
        if harmonics.sum() < 1e-8:
            harmonics[0] = 1

        def tone(freq):
            ph = 2 * np.pi * np.cumsum(freq) / rate
            # Cumulative sum introduces a one-sample phase offset; remove it.
            ph -= 2 * np.pi * freq / rate
            return ph

        if kind == 0:
            # Pitch drops rapidly after each impact; motion adds Doppler shift.
            reference = float(np.clip(z[:, A_REFERENCE].mean(), 0, 1))
            f = base * doppler * (1 + 1.6 * (1 - reference) * np.exp(-since / 0.025))
            ph = tone(f)
            # Integrate? Use a continuous phase oscillator and shape each strike.
            signal = np.zeros_like(t)
            for k, amp in enumerate(harmonics, 1):
                signal += amp * np.sin(k * ph) * np.exp(-since * (k - 1) * 5 * (1 - reference))
            env = pulse
        elif kind == 1:
            signal = np.zeros_like(t)
            sweep = 1 + 0.08 * np.sin(2 * np.pi * at * mean_tempo / 2)
            for ratio, level in ((1.0, 0.5), (1.25, 0.3), (1.5, 0.35)):
                ph = tone(base * ratio * doppler * sweep)
                for k, amp in enumerate(harmonics, 1):
                    signal += level * amp * np.sin(k * ph) / (1 + 0.08 * (k - 1))
            env = 0.22 + 0.78 * pulse
        else:
            f = 0.5 * base * doppler * (1 + 2.0 * np.exp(-since / 0.04))
            ph = tone(f)
            signal = np.zeros_like(t)
            for k, amp in enumerate(harmonics, 1):
                signal += amp * np.sin(k * ph)
            shimmer = np.sin(tone(3.0 * base * doppler)) * harmonics[-5]
            shimmer += 0.6 * np.sin(tone(4.0 * base * doppler))
            signal = signal + 0.22 * shimmer * pulse
            env = 0.08 + 0.92 * pulse

        # Very short attack suppresses discontinuities at periodic impacts.
        attack = np.clip(since / 0.003, 0, 1)
        env = env * attack
        norm = np.maximum(np.sum(harmonics), 1.0)
        signal = signal / (0.55 + 0.45 * norm)
        reference = float(np.clip(z[:, A_REFERENCE].mean(), 0, 1))
        # Reduce saturation for transferred timbres to preserve their harmonic balance.
        shaped = (1 - reference) * np.tanh(1.4 * signal) + reference * signal * 0.7
        mono = shaped * env * np.clip(interp(A_INTENSITY), 0, 1.5)
        angle = (pan + 1) * np.pi / 4
        stereo = np.stack([mono * np.cos(angle), mono * np.sin(angle)], axis=1)
        fade = min(len(t), int(0.015 * rate))
        stereo[-fade:] *= np.linspace(1, 0, fade)[:, None]
        peak = float(np.max(np.abs(stereo)))
        if peak > 0.95:
            stereo *= 0.95 / peak
        return stereo.astype(np.float32)


def pearson(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def av_sync(frames, audio, fps, sample_rate=44100):
    """Correlate decoded frame luminance with decoded audio RMS per video frame."""
    frames = np.asarray(frames)
    visual = frames.astype(np.float32).mean(axis=(1, 2, 3)) / 255.0
    audio_env = []
    for i in range(len(frames)):
        # Centered window around each frame; frame 0 uses a forward window.
        center = i / fps
        lo = int(round(max(0, center - 0.25 / fps) * sample_rate))
        hi = int(round(min(len(audio) / sample_rate, center + 0.75 / fps) * sample_rate))
        seg = audio[lo:max(hi, lo + 1)]
        audio_env.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    return pearson(visual, np.asarray(audio_env))
