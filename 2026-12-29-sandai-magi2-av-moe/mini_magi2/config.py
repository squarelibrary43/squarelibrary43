"""Configuration and spatiotemporal grid calculations for Mini-MAGI-2."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

TEXT, VIDEO, AUDIO = 0, 1, 2
MODALITIES = ("text", "video", "audio")

OFFICIAL_RESOLUTIONS = {
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1120, 832),
             "3:4": (832, 1120), "1:1": (960, 960), "21:9": (1472, 640)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (832, 624),
             "3:4": (624, 832), "1:1": (720, 720), "21:9": (1120, 480)},
}


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    fps: float
    frames: int
    latent_width: int
    latent_height: int
    latent_frames: int
    audio_frames: int
    audio_samples: int

    @property
    def duration(self) -> float:
        """Playback duration of the written video (every frame occupies 1/fps)."""
        return self.frames / self.fps

    @property
    def video_tokens(self) -> int:
        return self.latent_frames * self.latent_width * self.latent_height


@dataclass
class Magi2Config:
    name: str = "mini-magi2"
    num_layers: int = 6
    hidden_size: int = 64
    head_dim: int = 16
    num_heads_q: int = 8
    num_heads_kv: int = 2
    intermediate_size: int = 128
    mm_layers: tuple = (0, 5)
    moe_layers: tuple = (1, 2, 3, 4)
    num_experts: int = 16
    top_k: int = 2
    moe_num_heads: int = 4
    route_scale: float = 5.16
    expert_intermediate_size: int = 32
    shared_expert_intermediate_size: int = 64
    modality_specific_expert_intermediate_size: int = 64
    split_merge_intermediate_size: int = 64
    mhc_num_streams: int = 4
    use_multimodal_rope: bool = True
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 256
    sample_rate: int = 44100
    spatial_stride: int = 16
    temporal_stride: int = 4
    audio_latent_fps: float = 25.0
    num_inference_steps: int = 16
    align_time_axis: bool = True
    constrained_mhc: bool = True
    seed: int = 42

    def __post_init__(self):
        self.mm_layers = tuple(self.mm_layers)
        self.moe_layers = tuple(self.moe_layers)
        positive = (self.num_layers, self.hidden_size, self.head_dim, self.num_heads_q,
                    self.num_heads_kv, self.num_experts, self.top_k, self.moe_num_heads,
                    self.mhc_num_streams, self.sample_rate)
        if any(not isinstance(v, int) or v <= 0 for v in positive):
            raise ValueError("Model dimensions must be positive integers")
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError("num_heads_q must be divisible by num_heads_kv")
        if self.head_dim < 6 or self.head_dim % 2:
            raise ValueError("head_dim must be even and at least 6")
        if self.split_merge_intermediate_size % self.moe_num_heads:
            raise ValueError("split_merge_intermediate_size must divide into MoE heads")
        if self.top_k > self.num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        if set(self.mm_layers) & set(self.moe_layers):
            raise ValueError("Dense multimodal and MoE layers must be disjoint")
        if sorted((*self.mm_layers, *self.moe_layers)) != list(range(self.num_layers)):
            raise ValueError("mm_layers and moe_layers must partition all layers")
        if (self.video_in_channels, self.audio_in_channels) != (48, 64):
            raise ValueError("The local AV codec requires 48 video and 64 audio channels")

    @classmethod
    def mini(cls, **kwargs):
        return cls(**kwargs)

    @classmethod
    def official_482b(cls):
        return cls(
            name="MAGI-2-official-482B", num_layers=40, hidden_size=6144, head_dim=128,
            num_heads_q=64, num_heads_kv=8, intermediate_size=16384,
            mm_layers=(0, 1, 38, 39), moe_layers=tuple(range(2, 38)),
            num_experts=256, top_k=8, moe_num_heads=16, route_scale=5.16,
            expert_intermediate_size=2048, shared_expert_intermediate_size=2048,
            modality_specific_expert_intermediate_size=2048,
            split_merge_intermediate_size=8192, mhc_num_streams=4,
            text_in_channels=5120, audio_latent_fps=43.066,
        )

    @property
    def moe_config(self):
        return {
            "num_experts": self.num_experts, "top_k": self.top_k,
            "route_scale": self.route_scale, "num_heads": self.moe_num_heads,
            "moe_layers": list(self.moe_layers),
            "expert_intermediate_size": self.expert_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "modality_specific_expert_intermediate_size": self.modality_specific_expert_intermediate_size,
            "split_merge_intermediate_size": self.split_merge_intermediate_size,
        }

    @property
    def mhc_config(self):
        return {"num_stream": self.mhc_num_streams}

    def replace(self, **kwargs):
        return replace(self, **kwargs)

    def to_dict(self):
        d = asdict(self)
        d["mm_layers"] = list(self.mm_layers)
        d["moe_layers"] = list(self.moe_layers)
        return d

    def grid(self, seconds: float = 1.0, fps: float = 25, resolution: str = "mini",
             aspect_ratio: str = "16:9", width: int | None = None,
             height: int | None = None) -> Grid:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be a positive finite number")
        if fps not in (12.5, 25, 25.0):
            raise ValueError("fps must be 12.5 or 25")
        s = self.spatial_stride
        if resolution == "mini":
            w, h = 128, 80
        elif resolution in OFFICIAL_RESOLUTIONS:
            if aspect_ratio not in OFFICIAL_RESOLUTIONS[resolution]:
                raise ValueError(f"Unsupported aspect ratio: {aspect_ratio}")
            w, h = OFFICIAL_RESOLUTIONS[resolution][aspect_ratio]
        else:
            try:
                ws, hs = resolution.lower().split("x")
                w, h = int(ws), int(hs)
            except (ValueError, AttributeError) as e:
                raise ValueError("resolution must be mini, 540p, 720p, or WIDTHxHEIGHT") from e
        if width is not None:
            w = width
        if height is not None:
            h = height
        if w <= 0 or h <= 0:
            raise ValueError("width and height must be positive")
        w = max(s, int(math.floor(w / s + 0.5)) * s)
        h = max(s, int(math.floor(h / s + 0.5)) * s)
        # Smallest k such that 1 + 4k frames cover the requested duration.
        requested = max(1, math.ceil(seconds * fps - 1e-9))
        k = math.ceil((requested - 1) / self.temporal_stride)
        frames = 1 + self.temporal_stride * k
        duration = frames / fps
        audio_frames = max(2, math.ceil(duration * self.audio_latent_fps - 1e-9) + 1)
        return Grid(w, h, float(fps), frames, w // s, h // s, k + 1,
                    audio_frames, int(round(duration * self.sample_rate)))

    def analytical_accounting(self) -> dict:
        """Estimate main transformer weights without allocating official-size arrays."""
        c = self
        h, n = c.hidden_size, c.mhc_num_streams
        q, kv = c.num_heads_q * c.head_dim, c.num_heads_kv * c.head_dim
        attn = h * (q + 2 * kv) + q * h
        hc = 2 * (n * h * (2 * n + n * n))
        dense = 3 * h * c.intermediate_size
        d = c.split_merge_intermediate_size
        expert = 3 * (d // c.moe_num_heads) * c.expert_intermediate_size
        routed = c.moe_num_heads * c.num_experts * expert
        common = (2 * h * d + c.moe_num_heads * c.num_experts * (d // c.moe_num_heads)
                  + 3 * h * c.shared_expert_intermediate_size)
        specific = 3 * h * c.modality_specific_expert_intermediate_size
        nm, ne = len(c.mm_layers), len(c.moe_layers)
        adapters = (c.video_in_channels + c.audio_in_channels + c.text_in_channels) * n * h
        adapters += (c.video_in_channels + c.audio_in_channels) * h
        total = (nm * 3 * (attn + hc + dense)
                 + ne * (attn + hc + common + routed + 3 * specific) + adapters)
        active = (nm * (attn + hc + dense)
                  + ne * (attn + hc + common + c.moe_num_heads * c.top_k * expert + specific)
                  + adapters)
        return {"total_params": int(total), "active_params_per_token": int(active),
                "active_ratio": active / total, "bf16_bytes": int(total * 2),
                "fp32_bytes": int(total * 4)}
