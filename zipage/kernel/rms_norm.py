"""Fused RMSNorm Triton kernels.

Provides zero-centred RMSNorm (optionally fused with residual add) and gated
RMSNorm, which are common in modern transformer variants. Fusing them avoids
many small eager elementwise kernels in single-token decode.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _rmsnorm_zero_centered_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    res_out_ptr,
    M,
    N: tl.constexpr,
    eps: tl.float32,
    BLOCK_N: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        res = tl.load(
            residual_ptr + row * N + cols, mask=mask, other=0.0
        ).to(tl.float32)
        x = x + res
        tl.store(
            res_out_ptr + row * N + cols,
            x.to(res_out_ptr.dtype.element_ty),
            mask=mask,
        )
    var = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(var + eps)
    if HAS_WEIGHT:
        w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * (1.0 + w)
    tl.store(
        out_ptr + row * N + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _rmsnorm_gated_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rows,
    gate_t_stride,
    gate_h_stride,
    D: tl.constexpr,
    HV: tl.constexpr,
    eps: tl.float32,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    row_ids = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    rmask = row_ids < rows
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]
    offsets = row_ids[:, None] * D + cols[None, :]
    t_idx = row_ids // HV
    h_idx = row_ids % HV
    gate_offsets = (
        t_idx[:, None] * gate_t_stride
        + h_idx[:, None] * gate_h_stride
        + cols[None, :]
    )
    h = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(h * h, axis=1) / D
    h = h * tl.rsqrt(var[:, None] + eps)
    w = tl.load(weight_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
    h = h * w[None, :]
    g = tl.load(gate_ptr + gate_offsets, mask=mask, other=0.0).to(tl.float32)
    g = g * tl.sigmoid(g)
    y = h * g
    tl.store(
        out_ptr + offsets,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _rmsnorm_torch(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
    eps: float,
):
    orig_dtype = x.dtype
    xf = x.float()
    residual_out = None
    if residual is not None:
        xf = xf + residual.float()
        residual_out = xf.to(orig_dtype)
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * (1.0 + weight.float())
    return normed.to(orig_dtype), residual_out


def zero_centered_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
):
    """Zero-centred RMSNorm; optionally fuses (x + residual)."""
    orig_shape = x.shape
    n = orig_shape[-1]
    x2 = x.contiguous().reshape(-1, n)
    residual2 = (
        residual.contiguous().reshape(-1, n) if residual is not None else None
    )
    if not _use_triton(x2) or n > 8192:
        out, res_out = _rmsnorm_torch(x2, residual2, weight, eps)
        out = out.reshape(orig_shape)
        if res_out is not None:
            res_out = res_out.reshape(orig_shape)
        return out if residual is None else (out, res_out)
    out = torch.empty_like(x2)
    res_out = torch.empty_like(x2) if residual2 is not None else x2
    block_n = _next_pow2(n)
    grid = (x2.shape[0],)
    _rmsnorm_zero_centered_kernel[grid](
        x2,
        residual2 if residual2 is not None else x2,
        weight,
        out,
        res_out,
        x2.shape[0],
        N=n,
        eps=eps,
        BLOCK_N=block_n,
        HAS_RESIDUAL=residual2 is not None,
        HAS_WEIGHT=True,
        num_warps=8 if block_n >= 2048 else 4,
    )
    out = out.reshape(orig_shape)
    if residual is None:
        return out
    return out, res_out.reshape(orig_shape)


def gated_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
):
    orig_shape = x.shape
    d = orig_shape[-1]
    x2 = x.contiguous().reshape(-1, d)
    if not _use_triton(x2) or d > 1024:
        gate2 = gate.contiguous().reshape(-1, d)
        orig_dtype = x2.dtype
        h = x2.float()
        var = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(var + eps)
        h = weight * h.to(orig_dtype)
        h = h * F.silu(gate2.float())
        return h.to(orig_dtype).reshape(orig_shape)
    # Support strided gate tensors where the feature dimension is contiguous:
    # either [rows, D] with row stride or [B, HV, D] with token/head strides.
    if gate.ndim == 3 and gate.shape == orig_shape:
        hv = gate.shape[1]
        gate_t_stride = gate.stride(0)
        gate_h_stride = gate.stride(1)
        gate_ok = gate.stride(-1) == 1
    elif gate.ndim == 2 and gate.shape[0] == x2.shape[0] and gate.shape[1] == d:
        hv = 1
        gate_t_stride = gate.stride(0)
        gate_h_stride = 0
        gate_ok = gate.stride(-1) == 1
    else:
        gate = gate.contiguous()
        hv = 1
        gate_t_stride = d
        gate_h_stride = 0
        gate_ok = True
        if gate.ndim >= 2:
            gate = gate.reshape(x2.shape[0], d)
    if not gate_ok:
        gate = gate.contiguous()
        if gate.ndim == 3:
            hv = gate.shape[1]
            gate_t_stride = gate.stride(0)
            gate_h_stride = gate.stride(1)
        else:
            gate = gate.reshape(x2.shape[0], d)
            hv = 1
            gate_t_stride = d
            gate_h_stride = 0
    out = torch.empty_like(x2)
    rows, cols = x2.shape
    block_d = _next_pow2(cols)
    block_r = 8
    grid = (triton.cdiv(rows, block_r),)
    _rmsnorm_gated_kernel[grid](
        x2,
        gate,
        weight,
        out,
        rows,
        gate_t_stride,
        gate_h_stride,
        D=cols,
        HV=hv,
        eps=eps,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return out.reshape(orig_shape)
