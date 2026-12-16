"""Multi-token causal depthwise conv1d + SiLU with state snapshots."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _causal_conv1d_verify_kernel(
    state_ptr,
    x_ptr,
    weight_ptr,
    out_ptr,
    states_ptr,
    T,
    C,
    stride_x,
    K_STATE: tl.constexpr,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0)
    pid = tl.program_id(1)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    # window positions p = t-K+1 ... t
    for j in tl.static_range(0, K):
        p = t - K + 1 + j
        if p < 0:
            si = (K - 1) + p
            val = tl.load(
                state_ptr + offs * K_STATE + si, mask=mask, other=0.0
            ).to(tl.float32)
        else:
            val = tl.load(
                x_ptr + p * stride_x + offs, mask=mask, other=0.0
            ).to(tl.float32)
        w = tl.load(
            weight_ptr + offs * K + j, mask=mask, other=0.0
        ).to(tl.float32)
        acc += val * w
    y = acc * tl.sigmoid(acc)
    tl.store(out_ptr + t * C + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
    # state after token t is the last K-1 values in its window
    for jj in tl.static_range(0, K_STATE):
        p = t - (K_STATE - 1) + jj
        if p < 0:
            si = (K - 1) + p
            val2 = tl.load(
                state_ptr + offs * K_STATE + si, mask=mask, other=0.0
            ).to(tl.float32)
        else:
            val2 = tl.load(
                x_ptr + p * stride_x + offs, mask=mask, other=0.0
            ).to(tl.float32)
        tl.store(
            states_ptr + (t * C + offs) * K_STATE + jj,
            val2.to(states_ptr.dtype.element_ty),
            mask=mask,
        )


def causal_conv1d_verify(
    state: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
    states_out: torch.Tensor | None = None,
):
    """Process ``x`` of shape [T, C] sequentially from ``state`` [C, K-1].

    Does not mutate ``state``.  Returns ``out`` [T, C] and writes the conv
    state after each token to ``states_out`` [T, C, K-1].
    """
    T, C = x.shape
    k_state = state.shape[-1]
    K = weight.shape[-1]
    if out is None:
        out = torch.empty((T, C), dtype=x.dtype, device=x.device)
    if states_out is None:
        states_out = torch.empty(
            (T, C, k_state), dtype=x.dtype, device=x.device
        )
    if not _use_triton(x) or k_state != K - 1:
        cur = state.clone()
        for t in range(T):
            window = torch.cat(
                [cur.to(weight.dtype), x[t].to(weight.dtype).unsqueeze(-1)],
                dim=-1,
            ).unsqueeze(0)
            conv = torch.nn.functional.conv1d(
                window, weight.unsqueeze(1), groups=C
            ).squeeze(0).squeeze(-1)
            out[t] = torch.nn.functional.silu(conv).to(out.dtype)
            if k_state > 0:
                cur = window[0, :, -k_state:].to(state.dtype)
            states_out[t] = cur
        return out, states_out
    if x.stride(-1) != 1:
        x = x.contiguous()
    stride_x = x.stride(0)
    block_c = 128
    grid = (T, triton.cdiv(C, block_c))
    _causal_conv1d_verify_kernel[grid](
        state,
        x,
        weight,
        out,
        states_out,
        T,
        C,
        stride_x,
        K_STATE=k_state,
        K=K,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out, states_out
