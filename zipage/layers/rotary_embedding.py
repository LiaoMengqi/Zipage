import torch
from torch import nn
import math
from types import SimpleNamespace

try:
    from transformers.modeling_rope_utils import (
        ROPE_INIT_FUNCTIONS as _HF_ROPE_INIT_FUNCTIONS,
    )
except Exception:  # pragma: no cover - older transformers fallback
    _HF_ROPE_INIT_FUNCTIONS = {}


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def _compute_default_rope_parameters(base, dim, **kwargs) -> tuple["torch.Tensor", float]:
    attention_factor = 1.0
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    return inv_freq, attention_factor


def _compute_llama3_parameters(
    base, dim, **rope_kwargs
) -> tuple["torch.Tensor", float]:
    inv_freq, attention_factor = _compute_default_rope_parameters(base, dim)

    factor = rope_kwargs["factor"]  
    low_freq_factor = rope_kwargs["low_freq_factor"]
    high_freq_factor = rope_kwargs["high_freq_factor"]
    old_context_len = rope_kwargs["original_max_position_embeddings"]
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    
    inv_freq_llama = torch.where(
        wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
    )
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed_inv_freq = (
        1 - smooth_factor
    ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

    return inv_freq_llama, attention_factor


ROPE_INIT_FUNCTIONS = {
    "default": _compute_default_rope_parameters,
    "llama3": _compute_llama3_parameters,
}


def compute_rope_parameters(
    rope_type: str,
    base: float,
    rotary_dim: int,
    max_position: int,
    rope_scaling: dict | None = None,
):
    """Resolve RoPE frequencies, including HF scaling implementations."""
    if rope_type == "default":
        return _compute_default_rope_parameters(
            base=base, dim=rotary_dim
        )
    if rope_type == "llama3":
        return _compute_llama3_parameters(
            base=base, dim=rotary_dim, **(rope_scaling or {})
        )
    if rope_type == "dynamic":
        raise NotImplementedError(
            "Dynamic NTK RoPE scaling needs runtime sequence-length "
            "updates and is not supported"
        )
    initializer = _HF_ROPE_INIT_FUNCTIONS.get(rope_type)
    if initializer is None:
        raise NotImplementedError(f"Unsupported RoPE type: {rope_type}")
    params = dict(rope_scaling or {})
    params["rope_type"] = rope_type
    params.setdefault("rope_theta", base)
    partial = float(params.get("partial_rotary_factor", 1.0))
    cfg = SimpleNamespace(
        rope_parameters=params,
        rope_theta=base,
        head_dim=rotary_dim,
        hidden_size=rotary_dim,
        num_attention_heads=1,
        max_position_embeddings=int(max_position),
        original_max_position_embeddings=int(
            params.get(
                "original_max_position_embeddings", max_position
            )
        ),
        partial_rotary_factor=partial,
        standardize_rope_params=lambda: None,
    )
    return initializer(cfg)


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        if rope_scaling:
            self.rope_type = rope_scaling.get(
                "rope_type", rope_scaling.get("type", "default")
            )
        else:
            self.rope_type = "default"
        
        inv_freq, self.attention_scaling = compute_rope_parameters(
            self.rope_type,
            base,
            rotary_dim,
            max_position_embeddings,
            rope_scaling,
        )
        # Keep only the small frequency table.  Computing cos/sin from the
        # logical positions avoids a fixed max_position_embeddings cache and
        # lets compressed long-context requests keep advancing positions.
        self.register_buffer(
            "inv_freq",
            inv_freq.to(torch.float64),
            persistent=False,
        )

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(
            device=positions.device, dtype=torch.float64
        )
        freqs = (
            positions.to(torch.float64)[:, None] * inv_freq[None, :]
        )
        cos = (
            (freqs.cos() * self.attention_scaling)
            .to(torch.float32)
            .unsqueeze(1)
        )
        sin = (
            (freqs.sin() * self.attention_scaling)
            .to(torch.float32)
            .unsqueeze(1)
        )
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | None = None,
):
    # No process-global strong cache: the model instance owns its (small)
    # frequency buffer and releases it with the model/engine.
    return RotaryEmbedding(
        head_size, rotary_dim, max_position, base, rope_scaling=rope_scaling
    )
