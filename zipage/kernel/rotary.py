"""Fused partial rotary position embedding kernel."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _partial_rotary_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // H
    row = pid * HEAD_DIM
    offs = tl.arange(0, HALF)
    x1 = tl.load(x_ptr + row + offs).to(tl.float32)
    x2 = tl.load(x_ptr + row + HALF + offs).to(tl.float32)
    c1 = tl.load(cos_ptr + token * ROT_DIM + offs).to(tl.float32)
    c2 = tl.load(cos_ptr + token * ROT_DIM + HALF + offs).to(tl.float32)
    s1 = tl.load(sin_ptr + token * ROT_DIM + offs).to(tl.float32)
    s2 = tl.load(sin_ptr + token * ROT_DIM + HALF + offs).to(tl.float32)
    y1 = x1 * c1 - x2 * s1
    y2 = x2 * c2 + x1 * s2
    tl.store(out_ptr + row + offs, y1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + row + HALF + offs, y2.to(out_ptr.dtype.element_ty))
    if HEAD_DIM > ROT_DIM:
        pass_offs = tl.arange(0, BLOCK_PASS)
        for d0 in range(ROT_DIM, HEAD_DIM, BLOCK_PASS):
            cols = d0 + pass_offs
            mask = cols < HEAD_DIM
            val = tl.load(x_ptr + row + cols, mask=mask)
            tl.store(out_ptr + row + cols, val, mask=mask)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def partial_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply partial rotary embedding to x of shape [T, H, D].

    cos/sin have shape [T, rot_dim] where the second half duplicates the
    first half frequencies (as produced by standard partial-mRoPE text
    implementations).
    """
    t, h, head_dim = x.shape
    rot_dim = cos.shape[-1]
    half = rot_dim // 2
    if (
        not _use_triton(x)
        or not _is_pow2(half)
        or rot_dim % 2 != 0
        or rot_dim > head_dim
    ):
        # Fallback eager implementation.
        cos_b = cos.unsqueeze(1)
        sin_b = sin.unsqueeze(1)

        def _apply(tensor):
            x_rot, x_pass = tensor[..., :rot_dim], tensor[..., rot_dim:]
            x1 = x_rot[..., :half]
            x2 = x_rot[..., half:]
            rotated = torch.cat((-x2, x1), dim=-1)
            out_rot = x_rot * cos_b + rotated * sin_b
            return torch.cat([out_rot, x_pass], dim=-1)

        return _apply(x)

    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    block_pass = 64
    grid = (t * h,)
    _partial_rotary_kernel[grid](
        x_contig,
        cos_c,
        sin_c,
        out,
        H=h,
        HEAD_DIM=head_dim,
        ROT_DIM=rot_dim,
        HALF=half,
        BLOCK_PASS=block_pass,
        num_warps=1,
    )
    return out
