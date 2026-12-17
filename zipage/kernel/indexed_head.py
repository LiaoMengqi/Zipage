"""Draft-head helpers: candidate-restricted lm_head GEMV and token id mapping."""

import triton
import triton.language as tl
import torch


@triton.jit
def indexed_lmhead_kernel(
    hidden_ptr,
    weight_ptr,
    id_map_ptr,
    out_ptr,
    B,
    H,
    W,
    stride_hb,
    BLOCK_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    tok = tl.load(id_map_ptr + row)
    w_base = weight_ptr + tok * H
    b_offs = tl.arange(0, BLOCK_B)
    acc = tl.zeros((BLOCK_B,), dtype=tl.float32)
    offs_h = tl.arange(0, BLOCK_H)
    for d0 in range(0, H, BLOCK_H):
        offs = d0 + offs_h
        hmask = offs < H
        w = tl.load(w_base + offs, mask=hmask, other=0.0).to(tl.float32)
        h = tl.load(
            hidden_ptr
            + b_offs[:, None] * stride_hb
            + offs[None, :],
            mask=(b_offs < B)[:, None] & hmask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(h * w[None, :], axis=1)
    tl.store(
        out_ptr + b_offs * W + row,
        acc.to(out_ptr.dtype.element_ty),
        mask=b_offs < B,
    )


@triton.jit
def map_draft_tokens_kernel(local_ptr, id_map_ptr, out_ptr):
    i = tl.program_id(0)
    local = tl.load(local_ptr + i)
    tok = tl.load(id_map_ptr + local)
    tl.store(out_ptr + i, tok)


@triton.jit
def scatter_inverse_map_kernel(id_map_ptr, inv_ptr, W, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < W
    tok = tl.load(id_map_ptr + offs, mask=mask, other=0)
    tl.store(inv_ptr + tok, offs.to(tl.int32), mask=mask)


def indexed_lmhead(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    id_map: torch.Tensor,
    out: torch.Tensor,
):
    """Compute logits for candidate vocabulary rows.

    hidden: [B, H]; weight: [V, H]; id_map: [W]; out: [B, W].
    """
    B, H = hidden.shape
    W = id_map.shape[0]
    block_b = max(1, triton.next_power_of_2(B))
    indexed_lmhead_kernel[(W,)](
        hidden,
        weight,
        id_map,
        out,
        B,
        H,
        W,
        hidden.stride(0),
        BLOCK_B=block_b,
        BLOCK_H=256,
        num_warps=4,
    )


def map_draft_tokens(local: torch.Tensor, id_map: torch.Tensor, out: torch.Tensor):
    n = local.shape[0]
    map_draft_tokens_kernel[(n,)](local, id_map, out, num_warps=1)


def build_inverse_map(id_map: torch.Tensor, inv_map: torch.Tensor):
    W = id_map.shape[0]
    inv_map.fill_(-1)
    block = 256
    scatter_inverse_map_kernel[(triton.cdiv(W, block),)](
        id_map, inv_map, W, BLOCK=block, num_warps=4
    )
