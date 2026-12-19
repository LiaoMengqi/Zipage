import triton
import triton.language as tl
import torch
from zipage.kernel.utils import get_padded_headsize, _strides


@triton.jit
def attention_score_kernel(
    k_cache_ptr,
    query_cache_ptr,
    qk_buffer_ptr,
    seq_idx_ptr,
    block_table_ptr,
    stride_qy: tl.int64,
    stride_qs,
    stride_qc,
    stride_qh,
    stride_qd,
    stride_ky: tl.int64,
    stride_kb,
    stride_kc,
    stride_kh,
    stride_kd,
    stride_sy: tl.int64,
    stride_sb,
    stride_sh,
    stride_sc,
    stride_sm,
    stride_sd,
    stride_tb,
    stride_tn,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    ACTUAL_BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_GQA: tl.constexpr,
    softmax_scale: tl.float32,
    BLOCK_SIZE: tl.constexpr,
    QUERY_CACHE_LEN: tl.constexpr,
    max_num_blocks_per_seq: tl.int32,
):
    pid = tl.program_id(0)
    layer_id = tl.program_id(1)
    bsz = pid // (H_q * max_num_blocks_per_seq)
    rem = pid % (H_q * max_num_blocks_per_seq)
    head_id = rem // max_num_blocks_per_seq
    block_idx = rem % max_num_blocks_per_seq

    seq_id = tl.load(seq_idx_ptr + bsz)

    HEAD_RATIO: tl.constexpr = H_q // H_kv
    if IS_GQA:
        k_head_idx = head_id // HEAD_RATIO
    else:
        k_head_idx = head_id

    Q_base = (
        query_cache_ptr
        + seq_id * stride_qs
        + head_id * stride_qh
        + layer_id * stride_qy
    )

    block_id = tl.load(block_table_ptr + bsz * stride_tb + block_idx * stride_tn)
    if not block_id == -1:
        if block_id < 0:
            block_id = -block_id - 2
            last_block = True
        else:
            last_block = False
        qk_base = (
            qk_buffer_ptr
            + bsz * stride_sb
            + head_id * stride_sh
            + block_idx * stride_sm
            + layer_id * stride_sy
        )
        k_base = (
            k_cache_ptr
            + block_id * stride_kb
            + k_head_idx * stride_kh
            + layer_id * stride_ky
        )

        num_q_blocks = tl.cdiv(QUERY_CACHE_LEN, BLOCK_M)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        for q_id in range(num_q_blocks):
            q_rows = q_id * BLOCK_M + offs_m
            for K_OFFSET in range(0, BLOCK_SIZE, BLOCK_N):
                cols = K_OFFSET + offs_n
                # Chunk the head-dimension dot to avoid huge tile/register
                # pressure when head_dim is 256 (e.g. Qwen3.5-9B).
                qk = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for d_offset in range(0, ACTUAL_BLOCK_DMODEL, BLOCK_DMODEL):
                    offs_d = d_offset + tl.arange(0, BLOCK_DMODEL)
                    dmask = offs_d < ACTUAL_BLOCK_DMODEL
                    q_mask = (q_rows < QUERY_CACHE_LEN)[:, None] & dmask[None, :]
                    q = tl.load(
                        Q_base
                        + q_rows[:, None] * stride_qc
                        + offs_d[None, :] * stride_qd,
                        mask=q_mask,
                        other=0.0,
                    )
                    k = tl.load(
                        k_base
                        + offs_d[:, None] * stride_kd
                        + cols[None, :] * stride_kc,
                        mask=dmask[:, None] & (cols < BLOCK_SIZE)[None, :],
                        other=0.0,
                    )
                    qk += tl.dot(q, k)
                qk = qk * softmax_scale
                if last_block:
                    col_index = cols[None, :]
                    raw_index = tl.arange(
                        BLOCK_SIZE - QUERY_CACHE_LEN,
                        BLOCK_SIZE - QUERY_CACHE_LEN + BLOCK_M,
                    )[:, None]
                    raw_index = raw_index + q_id * BLOCK_M
                    mask = col_index > raw_index
                    qk = tl.where(mask, -float("inf"), qk)
                qk_mask = (q_rows < QUERY_CACHE_LEN)[:, None] & (
                    cols < BLOCK_SIZE
                )[None, :]
                tl.store(
                    qk_base
                    + q_rows[:, None] * stride_sc
                    + cols[None, :] * stride_sd,
                    qk.to(qk_buffer_ptr.dtype.element_ty),
                    mask=qk_mask,
                )


@triton.jit
def attention_lse_kernel(
    qk_buffer_ptr,
    lse_ptr,
    total_keys: tl.int32,
    stride_y: tl.int64,
    stride_b,
    stride_h,
    stride_q,
    stride_k,
    lse_stride_y: tl.int64,
    lse_stride_b,
    lse_stride_h,
    lse_stride_q,
    QUERY_CACHE_LEN: tl.constexpr,
    H_q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    layer_id = tl.program_id(1)
    q_idx = row % QUERY_CACHE_LEN
    rem = row // QUERY_CACHE_LEN
    head_idx = rem % H_q
    batch_idx = rem // H_q
    base = (
        qk_buffer_ptr
        + layer_id * stride_y
        + batch_idx * stride_b
        + head_idx * stride_h
        + q_idx * stride_q
    )
    offs = tl.arange(0, BLOCK_K)
    running_max = -float("inf")
    running_sum = 0.0
    for k_start in range(0, total_keys, BLOCK_K):
        cols = k_start + offs
        mask = cols < total_keys
        vals = tl.load(base + cols * stride_k, mask=mask, other=-float("inf")).to(tl.float32)
        chunk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(running_max, chunk_max)
        safe_new_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.where(
            running_max == -float("inf"),
            0.0,
            tl.exp(running_max - safe_new_max),
        )
        running_sum = running_sum * alpha + tl.sum(tl.exp(vals - safe_new_max), axis=0)
        running_max = new_max
    safe_max = tl.where(running_max == -float("inf"), 0.0, running_max)
    lse = safe_max + tl.log(tl.maximum(running_sum, 1e-30))
    lse = tl.where(running_sum == 0.0, 0.0, lse)
    tl.store(
        lse_ptr
        + layer_id * lse_stride_y
        + batch_idx * lse_stride_b
        + head_idx * lse_stride_h
        + q_idx * lse_stride_q,
        lse,
    )


@triton.jit
def attention_reduce_kernel_v2(
    qk_buffer_ptr,
    lse_ptr,
    out_ptr,
    total_keys: tl.int32,
    stride_y: tl.int64,
    stride_b,
    stride_h,
    stride_q,
    stride_k,
    lse_stride_y: tl.int64,
    lse_stride_b,
    lse_stride_h,
    lse_stride_q,
    out_stride_y: tl.int64,
    out_stride_b,
    out_stride_h,
    out_stride_k,
    QUERY_CACHE_LEN: tl.constexpr,
    H_q: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    batch_head = tl.program_id(1)
    layer_id = tl.program_id(2)
    kv_head = batch_head % (H_q // GROUP_SIZE)
    batch_idx = batch_head // (H_q // GROUP_SIZE)
    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < total_keys
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for q_idx in range(QUERY_CACHE_LEN):
        best = tl.full((BLOCK_K,), -float("inf"), dtype=tl.float32)
        for g in range(GROUP_SIZE):
            head_idx = kv_head * GROUP_SIZE + g
            qk_base = (
                qk_buffer_ptr
                + layer_id * stride_y
                + batch_idx * stride_b
                + head_idx * stride_h
                + q_idx * stride_q
            )
            logits = tl.load(
                qk_base + cols * stride_k, mask=mask, other=-float("inf")
            ).to(tl.float32)
            lse = tl.load(
                lse_ptr
                + layer_id * lse_stride_y
                + batch_idx * lse_stride_b
                + head_idx * lse_stride_h
                + q_idx * lse_stride_q
            )
            prob = tl.exp(logits - lse)
            best = tl.maximum(best, prob)
        acc += best
    acc = acc / QUERY_CACHE_LEN
    out_base = (
        out_ptr
        + layer_id * out_stride_y
        + batch_idx * out_stride_b
        + kv_head * out_stride_h
    )
    tl.store(out_base + cols * out_stride_k, acc.to(out_ptr.dtype.element_ty), mask=mask)


def attention_score(
    k_cache: torch.Tensor,
    query_cache: torch.Tensor,
    seq_idx: torch.Tensor,
    block_table: torch.Tensor,
    softmax_scale=None,
    reduced="mean",
    return_logits=False,
) -> torch.Tensor:
    """
    calculate attention scores, each sequence each layer's attention score is num_attention_heads * query_cache_len * cache_seqlens
    reduce the attention scores to num_kv_heads * query_cache_len * cache_seqlens by max reduce along query head
    then reduce the attention scores to num_attention_heads * cache_seqlens by mean reduce
    Arguments:
        k_cache: Shape (num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim) cached key
        query_cache: Shape (num_layers, max_num_seqs, query_cache_len, num_attention_heads, head_dim) cached query
        seq_idx: Shape (batch_size,) query cache index for each sequence
        block_table: Shape (batch_size, max_num_blocks_per_seq) each sequence KV cache actual position, -1 is padding
        softmax_scale: float
    Returns:
        reduced_scores: Shape (num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq, block_size)
    """
    # kernel config
    BLOCK_M = 16
    BLOCK_N = 64
    BLOCK_DMODEL = 64

    # get dims
    num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim = k_cache.shape
    _, _, query_cache_len, num_attention_heads, _ = query_cache.shape
    batch_size, max_num_blocks_per_seq = block_table.shape
    if softmax_scale is None:
        softmax_scale = query_cache.shape[-1] ** (-0.5)
    G_q = num_attention_heads // num_kv_heads
    IS_GQA = G_q > 1

    def normalize_current_segment(scores, block_table, qcl):
        """Divide current-segment keys by the queries that can see them."""
        bs = scores.shape[-1]
        tail_start = bs - qcl
        valid_blocks = (block_table != -1).sum(dim=1)
        last_valid = valid_blocks - 1
        if int(valid_blocks.max()) <= 0:
            return scores
        max_blocks = scores.shape[-2]
        block_idx = torch.arange(max_blocks, device=scores.device)
        slot = torch.arange(bs, device=scores.device)
        is_last = block_idx[None, :, None] == last_valid[:, None, None]
        is_tail = is_last & (slot[None, None, :] >= tail_start)
        denom = torch.where(
            slot >= tail_start,
            (bs - slot).float(),
            torch.full_like(slot, float(qcl), dtype=torch.float32),
        )
        factor = torch.ones(
            (scores.shape[1], max_blocks, bs),
            device=scores.device,
            dtype=torch.float32,
        )
        factor = torch.where(is_tail, qcl / denom[None, None, :], factor)
        return (scores.float() * factor[None, None]).to(scores.dtype)

    assert k_cache.is_contiguous()
    assert query_cache.is_contiguous()
    assert seq_idx.is_contiguous()
    assert block_table.is_contiguous()

    qk_buffer = torch.full(
        (
            num_layers,
            batch_size,
            num_attention_heads,
            query_cache_len,
            max_num_blocks_per_seq,
            block_size,
        ),
        -float("inf"),
        dtype=k_cache.dtype,
        device=k_cache.device,
    )

    grid_qk = (
        max_num_blocks_per_seq * batch_size * num_attention_heads,
        num_layers,
    )

    attention_score_kernel[grid_qk](
        k_cache_ptr=k_cache,
        query_cache_ptr=query_cache,
        qk_buffer_ptr=qk_buffer,
        seq_idx_ptr=seq_idx,
        block_table_ptr=block_table,
        **_strides(query_cache, "qy", "qs", "qc", "qh", "qd"),
        **_strides(k_cache, "ky", "kb", "kc", "kh", "kd"),
        **_strides(qk_buffer, "sy", "sb", "sh", "sc", "sm", "sd"),
        **_strides(block_table, "tb", "tn"),
        H_q=num_attention_heads,
        H_kv=num_kv_heads,
        BLOCK_M=BLOCK_M,
        BLOCK_DMODEL=BLOCK_DMODEL,
        ACTUAL_BLOCK_DMODEL=head_dim,
        BLOCK_N=BLOCK_N,
        IS_GQA=IS_GQA,
        softmax_scale=softmax_scale,
        BLOCK_SIZE=block_size,
        QUERY_CACHE_LEN=query_cache_len,
        max_num_blocks_per_seq=max_num_blocks_per_seq,
        num_warps=2,
    )

    qk_buffer = qk_buffer.reshape(
        num_layers, batch_size, num_attention_heads, query_cache_len, -1
    )
    if reduced not in ("mean", "max"):
        raise ValueError(f"Invalid reduction method: {reduced}")
    if not return_logits and reduced == "mean":
        total_keys = max_num_blocks_per_seq * block_size
        lse = torch.empty(
            (num_layers, batch_size, num_attention_heads, query_cache_len),
            dtype=torch.float32,
            device=k_cache.device,
        )
        rows = batch_size * num_attention_heads * query_cache_len
        attention_lse_kernel[(rows, num_layers)](
            qk_buffer,
            lse,
            total_keys,
            qk_buffer.stride(0),
            qk_buffer.stride(1),
            qk_buffer.stride(2),
            qk_buffer.stride(3),
            qk_buffer.stride(4),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            lse.stride(3),
            QUERY_CACHE_LEN=query_cache_len,
            H_q=num_attention_heads,
            BLOCK_K=256,
            num_warps=4,
        )
        reduced_scores = torch.empty(
            (
                num_layers,
                batch_size,
                num_kv_heads,
                max_num_blocks_per_seq,
                block_size,
            ),
            dtype=k_cache.dtype,
            device=k_cache.device,
        )
        out_flat = reduced_scores.view(
            num_layers, batch_size, num_kv_heads, total_keys
        )
        grid = (
            triton.cdiv(total_keys, 256),
            batch_size * num_kv_heads,
            num_layers,
        )
        attention_reduce_kernel_v2[grid](
            qk_buffer,
            lse,
            out_flat,
            total_keys,
            qk_buffer.stride(0),
            qk_buffer.stride(1),
            qk_buffer.stride(2),
            qk_buffer.stride(3),
            qk_buffer.stride(4),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            lse.stride(3),
            out_flat.stride(0),
            out_flat.stride(1),
            out_flat.stride(2),
            out_flat.stride(3),
            QUERY_CACHE_LEN=query_cache_len,
            H_q=num_attention_heads,
            GROUP_SIZE=G_q,
            BLOCK_K=256,
            num_warps=4,
        )
        return normalize_current_segment(
            reduced_scores, block_table, query_cache_len
        )

    if return_logits:
        logits = qk_buffer.clone()
    score = torch.softmax(qk_buffer, dim=-1)
    del qk_buffer
    if IS_GQA:
        score = score.view(
            num_layers, batch_size, num_kv_heads, G_q, query_cache_len, -1
        )
        reduced_scores = torch.max(score, dim=3).values
    else:
        reduced_scores = score
    del score
    reduced_scores = reduced_scores.reshape(
        num_layers,
        batch_size,
        num_kv_heads,
        query_cache_len,
        max_num_blocks_per_seq,
        block_size,
    )

    if reduced == "mean":
        reduced_scores = reduced_scores.mean(dim=3)
    else:
        reduced_scores = reduced_scores.max(dim=3).values
    if reduced == "mean":
        reduced_scores = normalize_current_segment(
            reduced_scores, block_table, query_cache_len
        )
    if return_logits:
        return reduced_scores, logits
    return reduced_scores
