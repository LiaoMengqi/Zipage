"""Threshold-free linear cosine redundancy score (DSA-style).

For each ``(layer, batch, kv_head)`` this computes

    s_i = sum_{j != i} cos(k_i, k_j)
        = u_i @ sum_j(u_j) - ||u_i||^2

where ``u_i`` are L2-normalized keys.  Unlike the legacy raw/lightning
redundancy kernels this score has no threshold and no ``zero_out`` dedup
state, and it never materializes an O(N^2) similarity matrix.
"""

import triton
import triton.language as tl
import torch

from zipage.kernel.utils import _strides


@triton.jit
def linear_redudancy_score_kernel(
    key_cache_ptr,
    out_ptr,
    block_table_ptr,
    stride_ky: tl.int64,
    stride_kb,
    stride_kl,
    stride_kh,
    stride_kd,
    stride_oy: tl.int64,
    stride_oz,
    stride_oh,
    stride_ob,
    stride_ol,
    stride_tz,
    stride_tb,
    max_num_blocks_per_seq: tl.int32,
    block_size: tl.constexpr,
    batch_size: tl.int32,
    num_kv_heads: tl.int32,
    head_dim: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    batch_idx = pid // num_kv_heads
    head_idx = pid % num_kv_heads
    layer_idx = tl.program_id(1)
    if batch_idx >= batch_size:
        return

    offs_d = tl.arange(0, BLOCK_D)
    dmask = offs_d < head_dim
    sum_vec = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # Pass 1: sum of normalized keys over all valid blocks.
    for block_idx in range(0, max_num_blocks_per_seq):
        block_id = tl.load(
            block_table_ptr
            + batch_idx * stride_tz
            + block_idx * stride_tb
        ).to(tl.int64)
        if block_id != -1:
            if block_id < 0:
                block_id = -block_id - 2
            key_base = (
                key_cache_ptr
                + block_id * stride_kb
                + head_idx * stride_kh
                + layer_idx * stride_ky
            )
            for s0 in range(0, block_size, BLOCK_S):
                slots = s0 + tl.arange(0, BLOCK_S)
                smask = slots < block_size
                key = tl.load(
                    key_base
                    + slots[:, None] * stride_kl
                    + offs_d[None, :] * stride_kd,
                    mask=smask[:, None] & dmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                norm = tl.sqrt(tl.sum(key * key, axis=1))
                norm = tl.maximum(norm, 1e-8)
                u = key / norm[:, None]
                sum_vec += tl.sum(tl.where(smask[:, None], u, 0.0), axis=0)

    # Pass 2: s_i = u_i . sum - ||u_i||^2, no pairwise matrix.
    for block_idx in range(0, max_num_blocks_per_seq):
        block_id = tl.load(
            block_table_ptr
            + batch_idx * stride_tz
            + block_idx * stride_tb
        ).to(tl.int64)
        if block_id != -1:
            if block_id < 0:
                block_id = -block_id - 2
            key_base = (
                key_cache_ptr
                + block_id * stride_kb
                + head_idx * stride_kh
                + layer_idx * stride_ky
            )
            out_base = (
                out_ptr
                + layer_idx * stride_oy
                + batch_idx * stride_oz
                + head_idx * stride_oh
                + block_idx * stride_ob
            )
            for s0 in range(0, block_size, BLOCK_S):
                slots = s0 + tl.arange(0, BLOCK_S)
                smask = slots < block_size
                key = tl.load(
                    key_base
                    + slots[:, None] * stride_kl
                    + offs_d[None, :] * stride_kd,
                    mask=smask[:, None] & dmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                norm = tl.sqrt(tl.sum(key * key, axis=1))
                norm = tl.maximum(norm, 1e-8)
                u = key / norm[:, None]
                score = tl.sum(u * sum_vec[None, :], axis=1) - tl.sum(
                    u * u, axis=1
                )
                tl.store(
                    out_base + slots * stride_ol,
                    score,
                    mask=smask,
                )


@triton.jit
def linear_block_redudancy_score_kernel(
    key_cache_ptr,
    out_ptr,
    block_table_ptr,
    stride_ky: tl.int64,
    stride_kb,
    stride_kl,
    stride_kh,
    stride_kd,
    stride_oy: tl.int64,
    stride_oz,
    stride_oh,
    stride_ob,
    stride_ol,
    stride_tz,
    stride_tb,
    max_num_blocks_per_seq: tl.int32,
    block_size: tl.constexpr,
    batch_size: tl.int32,
    num_kv_heads: tl.int32,
    head_dim: tl.constexpr,
    RED_BLOCK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Page-local linear cosine redundancy: one sum vector per RED_BLOCK slots."""
    pid = tl.program_id(0)
    batch_idx = pid // num_kv_heads
    head_idx = pid % num_kv_heads
    layer_idx = tl.program_id(1)
    if batch_idx >= batch_size:
        return

    offs_d = tl.arange(0, BLOCK_D)
    dmask = offs_d < head_dim
    for block_idx in range(0, max_num_blocks_per_seq):
        block_id = tl.load(
            block_table_ptr + batch_idx * stride_tz + block_idx * stride_tb
        ).to(tl.int64)
        if block_id != -1:
            if block_id < 0:
                block_id = -block_id - 2
            key_base = (
                key_cache_ptr
                + block_id * stride_kb
                + head_idx * stride_kh
                + layer_idx * stride_ky
            )
            out_base = (
                out_ptr
                + layer_idx * stride_oy
                + batch_idx * stride_oz
                + head_idx * stride_oh
                + block_idx * stride_ob
            )
            for g0 in range(0, block_size, RED_BLOCK):
                g_end = g0 + RED_BLOCK
                sum_vec = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for s0 in range(g0, g_end, BLOCK_S):
                    slots = s0 + tl.arange(0, BLOCK_S)
                    smask = (slots < block_size) & (slots < g_end)
                    key = tl.load(
                        key_base
                        + slots[:, None] * stride_kl
                        + offs_d[None, :] * stride_kd,
                        mask=smask[:, None] & dmask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    norm = tl.sqrt(tl.sum(key * key, axis=1))
                    norm = tl.maximum(norm, 1e-8)
                    u = key / norm[:, None]
                    sum_vec += tl.sum(
                        tl.where(smask[:, None], u, 0.0), axis=0
                    )
                for s0 in range(g0, g_end, BLOCK_S):
                    slots = s0 + tl.arange(0, BLOCK_S)
                    smask = (slots < block_size) & (slots < g_end)
                    key = tl.load(
                        key_base
                        + slots[:, None] * stride_kl
                        + offs_d[None, :] * stride_kd,
                        mask=smask[:, None] & dmask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    norm = tl.sqrt(tl.sum(key * key, axis=1))
                    norm = tl.maximum(norm, 1e-8)
                    u = key / norm[:, None]
                    score = tl.sum(u * sum_vec[None, :], axis=1) - tl.sum(
                        u * u, axis=1
                    )
                    tl.store(
                        out_base + slots * stride_ol,
                        score,
                        mask=smask,
                    )


def linear_redudancy_score(
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    temperature: float = 1.0,
    return_logits: bool = False,
    block_r: int = 0,
):
    """Return normalized linear cosine redundancy scores.

    The returned tensor has shape
    ``[layers, batch, kv_heads, max_blocks, block_size]`` and is softmax
    normalized per ``(layer, batch, kv_head)`` after division by
    ``temperature * sequence_length``.

    ``block_r > 0`` computes the cosine sum independently inside each
    contiguous group of ``block_r`` candidate slots, matching DSA
    ``selection_block=block_r``.  It must be a power-of-two divisor of the
    physical ``block_size``.
    """
    assert temperature > 0, "temperature must be positive"
    num_layers, _, block_size, num_kv_heads, head_dim = key_cache.shape
    batch_size, max_num_blocks_per_seq = block_table.shape
    out = torch.zeros(
        (num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq, block_size),
        device=key_cache.device,
        dtype=torch.float32,
    )
    block_d = triton.next_power_of_2(head_dim)
    grid = (batch_size * num_kv_heads, num_layers)
    if block_r > 0:
        if block_r > block_size or block_size % block_r != 0:
            raise ValueError(
                "redundancy_block_size must be a divisor of block_size "
                f"(got {block_r}, block_size={block_size})"
            )
        if block_r & (block_r - 1) != 0:
            raise ValueError("redundancy_block_size must be a power of two")
        linear_block_redudancy_score_kernel[grid](
            key_cache,
            out,
            block_table,
            **_strides(key_cache, "ky", "kb", "kl", "kh", "kd"),
            **_strides(out, "oy", "oz", "oh", "ob", "ol"),
            **_strides(block_table, "tz", "tb"),
            max_num_blocks_per_seq=max_num_blocks_per_seq,
            block_size=block_size,
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            RED_BLOCK=int(block_r),
            BLOCK_S=16,
            BLOCK_D=block_d,
            num_warps=4,
        )
    else:
        linear_redudancy_score_kernel[grid](
            key_cache,
            out,
            block_table,
            **_strides(key_cache, "ky", "kb", "kl", "kh", "kd"),
            **_strides(out, "oy", "oz", "oh", "ob", "ol"),
            **_strides(block_table, "tz", "tb"),
            max_num_blocks_per_seq=max_num_blocks_per_seq,
            block_size=block_size,
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            BLOCK_S=16,
            BLOCK_D=block_d,
            num_warps=4,
        )
    mask = (block_table == -1).unsqueeze(1).unsqueeze(-1).unsqueeze(0)
    out.masked_fill_(mask, float("-inf"))
    flat = out.view(num_layers, batch_size, num_kv_heads, -1)
    if return_logits:
        logits = out.clone()
    seq_length = (block_table != -1).sum(dim=-1) * block_size
    flat.div_(temperature * seq_length.unsqueeze(-1).unsqueeze(-1))
    flat.sub_(flat.max(dim=-1, keepdim=True).values)
    flat.copy_(flat.softmax(dim=-1))
    out = out.view(
        num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq, block_size
    )
    if return_logits:
        return logits, out
    return out


# Correct-spelling alias for callers that prefer it.
linear_redundancy_score = linear_redudancy_score
