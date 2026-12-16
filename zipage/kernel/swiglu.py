"""Fused SwiGLU kernel for fused gate/up projections."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _swiglu_kernel(
    gate_up_ptr,
    out_ptr,
    total,
    INTERMEDIATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    row = idx // INTERMEDIATE
    col = idx - row * INTERMEDIATE
    base = row * (2 * INTERMEDIATE) + col
    gate = tl.load(gate_up_ptr + base, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(
        gate_up_ptr + base + INTERMEDIATE, mask=mask, other=0.0
    ).to(tl.float32)
    y = (gate * tl.sigmoid(gate)) * up
    tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu(gate_up: torch.Tensor, intermediate_size: int) -> torch.Tensor:
    """Split a fused [..., 2 * intermediate] tensor and apply SwiGLU."""
    orig_shape = gate_up.shape[:-1]
    gate_up2 = gate_up.contiguous().reshape(-1, 2 * intermediate_size)
    rows = gate_up2.shape[0]
    if not _use_triton(gate_up2):
        gate, up = torch.split(
            gate_up2, [intermediate_size, intermediate_size], dim=-1
        )
        return (F.silu(gate) * up).reshape(*orig_shape, intermediate_size)
    out = torch.empty(
        (rows, intermediate_size),
        dtype=gate_up2.dtype,
        device=gate_up2.device,
    )
    total = rows * intermediate_size
    block = 1024
    grid = (triton.cdiv(total, block),)
    _swiglu_kernel[grid](
        gate_up2,
        out,
        total,
        INTERMEDIATE=intermediate_size,
        BLOCK=block,
        num_warps=4,
    )
    return out.reshape(*orig_shape, intermediate_size)
