"""Forward-time KV attention-score accumulation.

Instead of caching recent queries per sequence (query slots), attention layers
score their own queries against the KV cache during the forward pass and
accumulate (max-over-query-heads) softmax probabilities into a per-token score
cache indexed by physical KV block.  At compression time the accumulated sum is
divided by ``score_window_tokens`` to reproduce the mean over the last
``score_window_tokens`` tail queries of the last block.
"""

import triton
import triton.language as tl
import torch

from zipage.kernel.utils import _strides


@triton.jit
def _score_row_update(
    q_row_ptr,
    k_cache_ptr,
    score_cache_ptr,
    bt_row_ptr,
    sbt_row_ptr,
    slot,
    kv_head,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_tn,
    stride_stn,
    scale: tl.float32,
    block_size: tl.constexpr,
    tail_start: tl.constexpr,
    head_dim: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DO_RESET: tl.constexpr,
):
    slot_in_block = slot % block_size
    if DO_RESET:
        if slot_in_block == tail_start:
            num_blocks = slot // block_size + 1
            for b in range(0, num_blocks):
                sbid = tl.load(sbt_row_ptr + b * stride_stn).to(tl.int64)
                if sbid != -1:
                    if sbid < 0:
                        sbid = -sbid - 2
                    base = score_cache_ptr + sbid * stride_sb + kv_head * stride_sh
                    for s0 in range(0, block_size, 64):
                        so = s0 + tl.arange(0, 64)
                        tl.store(
                            base + so * stride_ss,
                            tl.zeros((64,), dtype=tl.float32),
                            mask=so < block_size,
                        )

    offs_g = tl.arange(0, BLOCK_M)
    gmask = offs_g < GROUP
    q_ptrs = (
        q_row_ptr
        + (kv_head * GROUP + offs_g)[:, None] * stride_qh
    )
    num_blocks = slot // block_size + 1

    m = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Pass 1: online softmax LSE per query head.
    for b in range(0, num_blocks):
        kv_bid = tl.load(bt_row_ptr + b * stride_tn).to(tl.int64)
        if kv_bid != -1:
            if kv_bid < 0:
                kv_bid = -kv_bid - 2
            block_start = b * block_size
            valid_slots = slot + 1 - block_start
            if valid_slots > block_size:
                valid_slots = block_size
            k_block = k_cache_ptr + kv_bid * stride_kb + kv_head * stride_kh
            for s0 in range(0, valid_slots, BLOCK_K):
                offs_k = s0 + tl.arange(0, BLOCK_K)
                kmask = offs_k < valid_slots
                logits = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                for d0 in range(0, head_dim, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    dmask = offs_d < head_dim
                    q_tile = tl.load(
                        q_ptrs + offs_d[None, :] * stride_qd,
                        mask=gmask[:, None] & dmask[None, :],
                        other=0.0,
                    )
                    k_tile = tl.load(
                        k_block
                        + offs_k[:, None] * stride_ks
                        + offs_d[None, :] * stride_kd,
                        mask=kmask[:, None] & dmask[None, :],
                        other=0.0,
                    )
                    logits += tl.dot(q_tile, tl.trans(k_tile))
                logits = logits * scale
                logits = tl.where(kmask[None, :], logits, -float("inf"))
                chunk_max = tl.max(logits, axis=1)
                new_m = tl.maximum(m, chunk_max)
                alpha = tl.exp(m - new_m)
                l = l * alpha + tl.sum(tl.exp(logits - new_m[:, None]), axis=1)
                m = new_m
    lse = m + tl.log(tl.maximum(l, 1e-30))

    # Pass 2: recompute probabilities, max over query heads, accumulate.
    for b in range(0, num_blocks):
        kv_bid = tl.load(bt_row_ptr + b * stride_tn).to(tl.int64)
        sbid = tl.load(sbt_row_ptr + b * stride_stn).to(tl.int64)
        if kv_bid != -1 and sbid != -1:
            if kv_bid < 0:
                kv_bid = -kv_bid - 2
            if sbid < 0:
                sbid = -sbid - 2
            block_start = b * block_size
            valid_slots = slot + 1 - block_start
            if valid_slots > block_size:
                valid_slots = block_size
            k_block = k_cache_ptr + kv_bid * stride_kb + kv_head * stride_kh
            s_block = score_cache_ptr + sbid * stride_sb + kv_head * stride_sh
            for s0 in range(0, valid_slots, BLOCK_K):
                offs_k = s0 + tl.arange(0, BLOCK_K)
                kmask = offs_k < valid_slots
                logits = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                for d0 in range(0, head_dim, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    dmask = offs_d < head_dim
                    q_tile = tl.load(
                        q_ptrs + offs_d[None, :] * stride_qd,
                        mask=gmask[:, None] & dmask[None, :],
                        other=0.0,
                    )
                    k_tile = tl.load(
                        k_block
                        + offs_k[:, None] * stride_ks
                        + offs_d[None, :] * stride_kd,
                        mask=kmask[:, None] & dmask[None, :],
                        other=0.0,
                    )
                    logits += tl.dot(q_tile, tl.trans(k_tile))
                logits = logits * scale
                logits = tl.where(kmask[None, :], logits, -float("inf"))
                probs = tl.exp(logits - lse[:, None])
                probs = tl.where(gmask[:, None], probs, 0.0)
                max_prob = tl.max(probs, axis=0)
                tl.atomic_add(
                    s_block + offs_k * stride_ss,
                    max_prob,
                    mask=kmask,
                )


@triton.jit
def decode_attn_score_kernel(
    q_ptr,
    k_cache_ptr,
    score_cache_ptr,
    context_lens_ptr,
    block_table_ptr,
    score_bt_ptr,
    slot_mapping_ptr,
    stride_ql,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_tb,
    stride_tn,
    stride_stb,
    stride_stn,
    scale: tl.float32,
    block_size: tl.constexpr,
    tail_start: tl.constexpr,
    head_dim: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    phys_slot = tl.load(slot_mapping_ptr + row)
    if phys_slot < 0:
        return
    slot = tl.load(context_lens_ptr + row) - 1
    if slot >= 0 and slot % block_size >= tail_start:
        _score_row_update(
            q_ptr + row * stride_ql,
            k_cache_ptr,
            score_cache_ptr,
            block_table_ptr + row * stride_tb,
            score_bt_ptr + row * stride_stb,
            slot,
            kv_head,
            stride_qh,
            stride_qd,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_kd,
            stride_sb,
            stride_ss,
            stride_sh,
            stride_tn,
            stride_stn,
            scale,
            block_size,
            tail_start,
            head_dim,
            GROUP,
            BLOCK_M,
            BLOCK_K,
            BLOCK_D,
            True,
        )


@triton.jit
def accumulate_attn_score_kernel(
    q_ptr,
    k_cache_ptr,
    score_cache_ptr,
    block_table_ptr,
    score_bt_ptr,
    row_q_ptr,
    row_batch_ptr,
    row_slots_ptr,
    stride_ql,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_tb,
    stride_tn,
    stride_stb,
    stride_stn,
    scale: tl.float32,
    block_size: tl.constexpr,
    tail_start: tl.constexpr,
    head_dim: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    i = tl.program_id(0)
    kv_head = tl.program_id(1)
    q_row = tl.load(row_q_ptr + i)
    batch = tl.load(row_batch_ptr + i)
    slot = tl.load(row_slots_ptr + i)
    _score_row_update(
        q_ptr + q_row * stride_ql,
        k_cache_ptr,
        score_cache_ptr,
        block_table_ptr + batch * stride_tb,
        score_bt_ptr + batch * stride_stb,
        slot,
        kv_head,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_tn,
        stride_stn,
        scale,
        block_size,
        tail_start,
        head_dim,
        GROUP,
        BLOCK_M,
        BLOCK_K,
        BLOCK_D,
        False,
    )


@triton.jit
def reset_attn_score_kernel(
    score_cache_ptr,
    block_table_ptr,
    score_bt_ptr,
    row_batch_ptr,
    row_slots_ptr,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_tb,
    stride_tn,
    stride_stb,
    stride_stn,
    block_size: tl.constexpr,
    tail_start: tl.constexpr,
):
    i = tl.program_id(0)
    kv_head = tl.program_id(1)
    slot = tl.load(row_slots_ptr + i)
    if slot % block_size == tail_start:
        batch = tl.load(row_batch_ptr + i)
        num_blocks = slot // block_size + 1
        bt_row_ptr = score_bt_ptr + batch * stride_stb
        for b in range(0, num_blocks):
            bid = tl.load(bt_row_ptr + b * stride_stn).to(tl.int64)
            if bid != -1:
                if bid < 0:
                    bid = -bid - 2
                base = score_cache_ptr + bid * stride_sb + kv_head * stride_sh
                for s0 in range(0, block_size, 64):
                    so = s0 + tl.arange(0, 64)
                    tl.store(
                        base + so * stride_ss,
                        tl.zeros((64,), dtype=tl.float32),
                        mask=so < block_size,
                    )


@triton.jit
def read_attn_score_kernel(
    score_cache_ptr,
    block_table_ptr,
    valid_blocks_ptr,
    out_ptr,
    stride_sy,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_tb,
    stride_tn,
    stride_oy,
    stride_ob,
    stride_oh,
    stride_obl,
    stride_os,
    inv_qcl: tl.float32,
    block_size: tl.constexpr,
    tail_start: tl.constexpr,
    BLOCK_S: tl.constexpr,
    batch_size: tl.int32,
    max_num_blocks_per_seq: tl.int32,
):
    pid = tl.program_id(0)
    layer_id = tl.program_id(1)
    head_idx = pid // (batch_size * max_num_blocks_per_seq)
    rem = pid % (batch_size * max_num_blocks_per_seq)
    batch_idx = rem // max_num_blocks_per_seq
    block_idx = rem % max_num_blocks_per_seq
    out_base = (
        out_ptr
        + layer_id * stride_oy
        + batch_idx * stride_ob
        + head_idx * stride_oh
        + block_idx * stride_obl
    )
    bid = tl.load(
        block_table_ptr + batch_idx * stride_tb + block_idx * stride_tn
    ).to(tl.int64)
    valid_blocks = tl.load(valid_blocks_ptr + batch_idx).to(tl.int32)
    for s0 in range(0, block_size, BLOCK_S):
        offs = s0 + tl.arange(0, BLOCK_S)
        mask = offs < block_size
        if bid == -1:
            vals = tl.zeros((BLOCK_S,), dtype=tl.float32)
        else:
            if bid < 0:
                bid = -bid - 2
            vals = tl.load(
                score_cache_ptr
                + layer_id * stride_sy
                + bid * stride_sb
                + offs * stride_ss
                + head_idx * stride_sh,
                mask=mask,
                other=0.0,
            )
        # Query-window scores are accumulated over the QCL tail queries.
        # Keys inside that tail window are only visible to the queries from
        # their own slot onward; older keys are visible to all QCL queries.
        old_key_score = vals * inv_qcl
        tail_key_score = vals / (block_size - offs).to(tl.float32)
        is_tail_key = (
            (block_idx == valid_blocks - 1)
            & (offs >= tail_start)
            & (bid != -1)
        )
        out_vals = tl.where(is_tail_key, tail_key_score, old_key_score)
        tl.store(
            out_base + offs * stride_os,
            out_vals.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _group_layout(num_heads: int, num_kv_heads: int):
    group = num_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group))
    return group, block_m


def attn_score_decode_step(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    score_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    score_block_tables: torch.Tensor,
    slot_mapping: torch.Tensor,
    scale: float,
    block_size: int,
    tail_start: int,
):
    """Accumulate tail-query attention scores for a decode forward step.

    q: [batch, H_q, D]; k_cache: [num_blocks, block_size, H_kv, D];
    score_cache: [num_blocks, block_size, H_kv] float32 (one layer);
    context_lens: [batch] logical kv length including current token;
    block_tables: [batch, max_blocks] physical KV table;
    score_block_tables: [batch, max_blocks] request-local score table.
    """
    if score_cache.numel() == 0 or q.numel() == 0:
        return
    batch, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    group, block_m = _group_layout(num_heads, num_kv_heads)
    decode_attn_score_kernel[(batch, num_kv_heads)](
        q,
        k_cache,
        score_cache,
        context_lens,
        block_tables,
        score_block_tables,
        slot_mapping,
        **_strides(q, "ql", "qh", "qd"),
        **_strides(k_cache, "kb", "ks", "kh", "kd"),
        **_strides(score_cache, "sb", "ss", "sh"),
        **_strides(block_tables, "tb", "tn"),
        **_strides(score_block_tables, "stb", "stn"),
        scale=float(scale),
        block_size=block_size,
        tail_start=tail_start,
        head_dim=head_dim,
        GROUP=group,
        BLOCK_M=block_m,
        # Larger K chunks cut loop iterations and q-tile reloads substantially
        # (benchmarked: ~33% faster at 4k tokens, ~47% at 128k, while staying
        # within the shared-memory limit; BLOCK_K=512 exceeds it).
        BLOCK_K=256,
        BLOCK_D=64,
        num_warps=4,
    )


def attn_score_rows_apply(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    score_cache: torch.Tensor,
    block_tables: torch.Tensor,
    score_block_tables: torch.Tensor,
    row_q: torch.Tensor,
    row_batch: torch.Tensor,
    row_slots: torch.Tensor,
    scale: float,
    block_size: int,
    tail_start: int,
):
    """Reset (on new block tail) and accumulate attention scores for query rows.

    q: [num_rows, H_q, D]; row_q holds row indices into q; row_slots holds
    logical KV slots of each query; row_batch indexes block_tables rows.
    """
    if score_cache.numel() == 0 or row_q.numel() == 0:
        return
    num_heads = q.shape[1]
    head_dim = q.shape[2]
    num_kv_heads = k_cache.shape[2]
    group, block_m = _group_layout(num_heads, num_kv_heads)
    num_rows = row_q.shape[0]
    reset_attn_score_kernel[(num_rows, num_kv_heads)](
        score_cache,
        block_tables,
        score_block_tables,
        row_batch,
        row_slots,
        **_strides(score_cache, "sb", "ss", "sh"),
        **_strides(block_tables, "tb", "tn"),
        **_strides(score_block_tables, "stb", "stn"),
        block_size=block_size,
        tail_start=tail_start,
        num_warps=1,
    )
    accumulate_attn_score_kernel[(num_rows, num_kv_heads)](
        q,
        k_cache,
        score_cache,
        block_tables,
        score_block_tables,
        row_q,
        row_batch,
        row_slots,
        **_strides(q, "ql", "qh", "qd"),
        **_strides(k_cache, "kb", "ks", "kh", "kd"),
        **_strides(score_cache, "sb", "ss", "sh"),
        **_strides(block_tables, "tb", "tn"),
        **_strides(score_block_tables, "stb", "stn"),
        scale=float(scale),
        block_size=block_size,
        tail_start=tail_start,
        head_dim=head_dim,
        GROUP=group,
        BLOCK_M=block_m,
        BLOCK_K=256,
        BLOCK_D=64,
        num_warps=4,
    )


def read_attn_scores(
    score_cache: torch.Tensor,
    block_tables: torch.Tensor,
    score_window_tokens: int,
    out_dtype: torch.dtype,
):
    """Gather accumulated scores for block_tables into attention_score layout.

    Returns [num_layers, batch, H_kv, max_blocks, block_size] with scores
    divided by ``score_window_tokens``.
    """
    num_layers, _, block_size, num_kv_heads = score_cache.shape
    batch_size, max_num_blocks_per_seq = block_tables.shape
    out = torch.empty(
        (
            num_layers,
            batch_size,
            num_kv_heads,
            max_num_blocks_per_seq,
            block_size,
        ),
        dtype=out_dtype,
        device=score_cache.device,
    )
    BLOCK_S = 256
    grid = (batch_size * num_kv_heads * max_num_blocks_per_seq, num_layers)
    valid_blocks = (block_tables != -1).sum(dim=1).to(
        device=score_cache.device, dtype=torch.int32
    )
    read_attn_score_kernel[grid](
        score_cache,
        block_tables,
        valid_blocks,
        out,
        **_strides(score_cache, "sy", "sb", "ss", "sh"),
        **_strides(block_tables, "tb", "tn"),
        **_strides(out, "oy", "ob", "oh", "obl", "os"),
        inv_qcl=1.0 / float(score_window_tokens),
        block_size=block_size,
        tail_start=block_size - int(score_window_tokens),
        BLOCK_S=BLOCK_S,
        batch_size=batch_size,
        max_num_blocks_per_seq=max_num_blocks_per_seq,
        num_warps=4,
    )
    return out
