"""FP8 (E4M3FN) linear support.

Weights are per-output-channel quantized as
    scale[n] = max(|W[n, :]|) / 448
    W_fp8[n, k] = clamp(W[n, k] / scale[n], -448, 448)
and stored contiguous as [N, K] (scale is stored as [1, N] contiguous).

Decode with a single token (M == 1) uses a weight-only FP8 GEMV Triton kernel
(BF16 activations, no activation quantization).  Batches/prefill use dynamic
per-row FP8 activation quantization followed by ``torch._scaled_mm`` row-wise
scaled GEMM (CUTLASS).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

FP8_MAX = 448.0


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


def quantize_weight_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] weight matrix to FP8 [N, K] plus [1, N] scale."""
    w = weight.detach().float()
    n, k = w.shape
    amax = w.abs().amax(dim=1)
    scale = (amax.clamp_min(1e-12) / FP8_MAX).to(torch.float32)
    wq = (w / scale[:, None]).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return wq.contiguous(), scale.view(1, n).contiguous()


@triton.jit
def _fp8_gemv_kernel(
    x_ptr,
    w_ptr,
    scale_ptr,
    y_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    acc = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + n * K + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    scale = tl.load(scale_ptr + n).to(tl.float32)
    tl.store(
        y_ptr + n,
        (acc * scale).to(y_ptr.dtype.element_ty),
    )


@triton.jit
def _quantize_act_kernel(
    x_ptr,
    xq_ptr,
    scale_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * K
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax, 1e-12) / 448.0
    tl.store(scale_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(v / scale, -448.0), 448.0)
        tl.store(
            xq_ptr + base + offs,
            q.to(xq_ptr.dtype.element_ty),
            mask=mask,
        )


def quantize_activation_fp8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 quantization of a [M, K] activation matrix."""
    m, k = x.shape
    if not _use_triton(x):
        xf = x.float()
        amax = xf.abs().amax(dim=1).clamp_min(1e-12)
        scale = (amax / FP8_MAX).to(torch.float32)
        xq = (xf / scale[:, None]).clamp_(-FP8_MAX, FP8_MAX).to(
            torch.float8_e4m3fn
        )
        return xq, scale.view(m, 1).contiguous()
    xq = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((m,), dtype=torch.float32, device=x.device)
    block_k = 1024
    _quantize_act_kernel[(m,)](
        x.contiguous(),
        xq,
        scale,
        k,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return xq, scale.view(m, 1).contiguous()


def fp8_linear(
    x: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Compute x @ dequant(weight_fp8) with output shape [..., N].

    weight_fp8: [N, K] FP8, weight_scale: [1, N] float32.
    """
    orig_shape = x.shape
    n, k = weight_fp8.shape
    x2 = x.contiguous().reshape(-1, k)
    m = x2.shape[0]
    if not _use_triton(x2):
        w = (weight_fp8.float() * weight_scale.view(n, 1)).to(x2.dtype)
        return F.linear(x2, w).reshape(*orig_shape[:-1], n)

    if m == 1:
        out = torch.empty((1, n), dtype=x2.dtype, device=x2.device)
        block_k = 1024
        _fp8_gemv_kernel[(n,)](
            x2[0],
            weight_fp8,
            weight_scale.view(-1),
            out[0],
            k,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out.reshape(*orig_shape[:-1], n)

    xq, x_scale = quantize_activation_fp8(x2)
    out = torch._scaled_mm(
        xq,
        weight_fp8.t(),
        scale_a=x_scale,
        scale_b=weight_scale,
        out_dtype=x2.dtype,
    )
    return out.reshape(*orig_shape[:-1], n)
