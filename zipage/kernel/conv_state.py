"""Fused causal depthwise conv1d + SiLU update for single-step decode."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _causal_conv1d_state_silu_kernel(
    state_ptr,
    x_ptr,
    weight_ptr,
    out_ptr,
    conv_dim,
    K_STATE: tl.constexpr,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < conv_dim
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    if K_STATE > 0:
        for j in tl.static_range(0, K_STATE):
            state = tl.load(
                state_ptr + offs * K_STATE + j, mask=mask, other=0.0
            ).to(tl.float32)
            w = tl.load(
                weight_ptr + offs * K + j, mask=mask, other=0.0
            ).to(tl.float32)
            acc += state * w
    x_raw = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    w_last = tl.load(weight_ptr + offs * K + (K - 1), mask=mask, other=0.0).to(
        tl.float32
    )
    acc += x * w_last
    y = acc * tl.sigmoid(acc)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
    if K_STATE > 1:
        for j in tl.static_range(0, K_STATE - 1):
            nxt = tl.load(
                state_ptr + offs * K_STATE + (j + 1), mask=mask, other=0.0
            )
            tl.store(state_ptr + offs * K_STATE + j, nxt, mask=mask)
    if K_STATE > 0:
        tl.store(
            state_ptr + offs * K_STATE + (K_STATE - 1),
            x_raw.to(state_ptr.dtype.element_ty),
            mask=mask,
        )


def causal_conv1d_state_silu(
    state: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-token depthwise causal conv1d followed by SiLU.

    ``state`` is updated in place and has shape [channels, K-1]; ``x`` has
    shape [channels]; ``weight`` has shape [channels, K].  This is equivalent
    to ``F.silu(F.conv1d(cat(state, x), weight, groups=channels))``.
    """
    channels = x.shape[0]
    k_state = state.shape[-1]
    k = weight.shape[-1]
    if out is None:
        out = torch.empty_like(x)
    if not _use_triton(x) or k_state != k - 1:
        # Fallback (also covers unusual layouts).
        window = torch.cat(
            [state.to(weight.dtype), x.to(weight.dtype).unsqueeze(-1)], dim=-1
        ).unsqueeze(0)
        conv_out = torch.nn.functional.conv1d(
            window, weight.unsqueeze(1), groups=channels
        ).squeeze(0).squeeze(-1)
        out.copy_(torch.nn.functional.silu(conv_out).to(out.dtype))
        if k_state > 0:
            state.copy_(window[0, :, -k_state:].to(state.dtype))
        return out
    block_c = 128
    grid = (triton.cdiv(channels, block_c),)
    _causal_conv1d_state_silu_kernel[grid](
        state,
        x,
        weight,
        out,
        channels,
        K_STATE=k_state,
        K=k,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out
