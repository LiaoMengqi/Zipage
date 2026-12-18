import triton
import triton.language as tl
import torch
from zipage.kernel.utils import _strides


@triton.jit
def compress_kv_prefix_kernel(
    flag_ptr,
    block_table_ptr,
    prefix_ptr,
    stride_fy: tl.int64,
    stride_fz,
    stride_fh,
    stride_fb,
    stride_fs,
    stride_tb,
    stride_tn,
    stride_py: tl.int64,
    stride_pz,
    stride_ph,
    stride_pb,
    block_size: tl.constexpr,
    BLOCK_S: tl.constexpr,
    max_num_blocks_per_seq: tl.int32,
    batch_size: tl.int32,
):
    """Exclusive prefix count of kept slots per KV block (+ total at the end)."""
    pid = tl.program_id(0)
    layer_id = tl.program_id(1)
    batch_idx = pid % batch_size
    head_idx = pid // batch_size

    flag_base = (
        flag_ptr + batch_idx * stride_fz + head_idx * stride_fh + layer_id * stride_fy
    )
    prefix_base = (
        prefix_ptr
        + batch_idx * stride_pz
        + head_idx * stride_ph
        + layer_id * stride_py
    )
    running = 0
    for block_idx in range(max_num_blocks_per_seq):
        block_id = tl.load(
            block_table_ptr + batch_idx * stride_tb + block_idx * stride_tn
        )
        count = 0
        if not block_id == -1:
            for s0 in range(0, block_size, BLOCK_S):
                offs_s = s0 + tl.arange(0, BLOCK_S)
                smask = offs_s < block_size
                flags = tl.load(
                    flag_base + block_idx * stride_fb + offs_s * stride_fs,
                    mask=smask,
                    other=0,
                )
                count += tl.sum(flags.to(tl.int32), axis=0)
        tl.store(prefix_base + block_idx * stride_pb, running)
        running += count
    tl.store(prefix_base + max_num_blocks_per_seq * stride_pb, running)


@triton.jit
def compress_kv_gather_kernel(
    key_ptr,
    value_ptr,
    flag_ptr,
    block_table_ptr,
    prefix_ptr,
    scratch_k_ptr,
    scratch_v_ptr,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_fz,
    stride_fh,
    stride_fb,
    stride_fs,
    stride_tb,
    stride_tn,
    stride_pz,
    stride_ph,
    stride_pb,
    stride_skz,
    stride_skt,
    stride_skh,
    stride_skd,
    stride_svz,
    stride_svt,
    stride_svh,
    stride_svd,
    BLOCK_D: tl.constexpr,
    MODEL_D: tl.constexpr,
    NUM_D_CHUNKS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    block_size: tl.constexpr,
    num_kv_heads: tl.int32,
    max_num_blocks_per_seq: tl.int32,
):
    """Gather kept slots of one layer into packed scratch token order."""
    pid = tl.program_id(0)
    block_idx = pid % max_num_blocks_per_seq
    tmp = pid // max_num_blocks_per_seq
    d_chunk = tmp % NUM_D_CHUNKS
    tmp = tmp // NUM_D_CHUNKS
    head_idx = tmp % num_kv_heads
    batch_idx = tmp // num_kv_heads

    block_id = tl.load(
        block_table_ptr + batch_idx * stride_tb + block_idx * stride_tn
    ).to(tl.int64)
    if not block_id == -1:
        if block_id < 0:
            block_id = -block_id - 2
        d_offs = d_chunk * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = d_offs < MODEL_D
        key_base = key_ptr + head_idx * stride_kh
        value_base = value_ptr + head_idx * stride_vh
        flag_base = (
            flag_ptr + batch_idx * stride_fz + head_idx * stride_fh + block_idx * stride_fb
        )
        base = tl.load(
            prefix_ptr + batch_idx * stride_pz + head_idx * stride_ph + block_idx * stride_pb
        )
        sk_base = scratch_k_ptr + batch_idx * stride_skz + head_idx * stride_skh
        sv_base = scratch_v_ptr + batch_idx * stride_svz + head_idx * stride_svh
        for s0 in range(0, block_size, BLOCK_S):
            offs_s = s0 + tl.arange(0, BLOCK_S)
            smask = offs_s < block_size
            flags = tl.load(flag_base + offs_s * stride_fs, mask=smask, other=0).to(
                tl.int32
            )
            valid = (flags != 0) & smask
            cum = tl.cumsum(flags, axis=0)
            dest = base + cum - 1
            dest_safe = tl.where(valid, dest, 0)
            k = tl.load(
                key_base
                + block_id * stride_kb
                + offs_s[:, None] * stride_ks
                + d_offs[None, :] * stride_kd,
                mask=valid[:, None] & dmask[None, :],
                other=0.0,
            )
            v = tl.load(
                value_base
                + block_id * stride_vb
                + offs_s[:, None] * stride_vs
                + d_offs[None, :] * stride_vd,
                mask=valid[:, None] & dmask[None, :],
                other=0.0,
            )
            tl.store(
                sk_base + dest_safe[:, None] * stride_skt + d_offs[None, :] * stride_skd,
                k,
                mask=valid[:, None] & dmask[None, :],
            )
            tl.store(
                sv_base + dest_safe[:, None] * stride_svt + d_offs[None, :] * stride_svd,
                v,
                mask=valid[:, None] & dmask[None, :],
            )
            base += tl.sum(flags, axis=0)


@triton.jit
def compress_kv_scatter_kernel(
    key_ptr,
    value_ptr,
    target_block_table_ptr,
    prefix_ptr,
    scratch_k_ptr,
    scratch_v_ptr,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_ttb,
    stride_ttn,
    stride_pz,
    stride_ph,
    stride_pb,
    stride_skz,
    stride_skt,
    stride_skh,
    stride_skd,
    stride_svz,
    stride_svt,
    stride_svh,
    stride_svd,
    BLOCK_D: tl.constexpr,
    MODEL_D: tl.constexpr,
    NUM_D_CHUNKS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    block_size: tl.constexpr,
    num_kv_heads: tl.int32,
    max_num_blocks_per_seq: tl.int32,
    num_target_pages: tl.int32,
):
    """Write packed scratch pages into their target KV blocks."""
    pid = tl.program_id(0)
    page_idx = pid % num_target_pages
    tmp = pid // num_target_pages
    d_chunk = tmp % NUM_D_CHUNKS
    tmp = tmp // NUM_D_CHUNKS
    head_idx = tmp % num_kv_heads
    batch_idx = tmp // num_kv_heads

    target_block_id = tl.load(
        target_block_table_ptr + batch_idx * stride_ttb + page_idx * stride_ttn
    ).to(tl.int64)
    if not target_block_id == -1:
        total_kept = tl.load(
            prefix_ptr
            + batch_idx * stride_pz
            + head_idx * stride_ph
            + max_num_blocks_per_seq * stride_pb
        )
        d_offs = d_chunk * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = d_offs < MODEL_D
        key_base = key_ptr + head_idx * stride_kh
        value_base = value_ptr + head_idx * stride_vh
        sk_base = scratch_k_ptr + batch_idx * stride_skz + head_idx * stride_skh
        sv_base = scratch_v_ptr + batch_idx * stride_svz + head_idx * stride_svh
        page_base = page_idx * block_size
        if page_base < total_kept:
            for s0 in range(0, block_size, BLOCK_S):
                slot_offs = s0 + tl.arange(0, BLOCK_S)
                pos = page_base + slot_offs
                smask = (slot_offs < block_size) & (pos < total_kept)
                k = tl.load(
                    sk_base + pos[:, None] * stride_skt + d_offs[None, :] * stride_skd,
                    mask=smask[:, None] & dmask[None, :],
                    other=0.0,
                )
                v = tl.load(
                    sv_base + pos[:, None] * stride_svt + d_offs[None, :] * stride_svd,
                    mask=smask[:, None] & dmask[None, :],
                    other=0.0,
                )
                tl.store(
                    key_base
                    + target_block_id * stride_kb
                    + slot_offs[:, None] * stride_ks
                    + d_offs[None, :] * stride_kd,
                    k,
                    mask=smask[:, None] & dmask[None, :],
                )
                tl.store(
                    value_base
                    + target_block_id * stride_vb
                    + slot_offs[:, None] * stride_vs
                    + d_offs[None, :] * stride_vd,
                    v,
                    mask=smask[:, None] & dmask[None, :],
                )


@triton.jit
def compress_kv_sequential_kernel(
    key_ptr,
    value_ptr,
    flag_ptr,
    block_table_ptr,
    target_block_table_ptr,
    stride_ky: tl.int64,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vy: tl.int64,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_fy: tl.int64,
    stride_fz,
    stride_fh,
    stride_fb,
    stride_fs,
    stride_tb,
    stride_tn,
    stride_ttb,
    stride_ttn,
    BLOCK_D: tl.constexpr,
    MODEL_D: tl.constexpr,
    NUM_D_CHUNKS: tl.constexpr,
    block_size: tl.constexpr,
    batch_size: tl.int32,
    max_num_blocks_per_seq: tl.int32,
):
    """Fallback sequential compaction for very large target tables."""
    pid = tl.program_id(0)
    layer_id = tl.program_id(1)
    batch_idx = pid % batch_size
    rem = pid // batch_size
    head_idx = rem // NUM_D_CHUNKS
    d_chunk = rem % NUM_D_CHUNKS
    d_offs = d_chunk * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d_offs < MODEL_D

    key_base = key_ptr + head_idx * stride_kh + layer_id * stride_ky
    value_base = value_ptr + head_idx * stride_vh + layer_id * stride_vy
    flag_base = (
        flag_ptr + batch_idx * stride_fz + head_idx * stride_fh + layer_id * stride_fy
    )

    block_id = tl.load(target_block_table_ptr + batch_idx * stride_ttb).to(
        tl.int64
    )
    key_save_ptr = key_base + block_id * stride_kb
    value_save_ptr = value_base + block_id * stride_vb
    pos = 0
    for block_idx in range(max_num_blocks_per_seq):
        block_id = tl.load(
            block_table_ptr + block_idx * stride_tn + batch_idx * stride_tb
        ).to(tl.int64)
        if not block_id == -1:
            if block_id < 0:
                block_id = -block_id - 2
            for slot_idx in range(block_size):
                flag = tl.load(flag_base + block_idx * stride_fb + slot_idx * stride_fs)
                if flag:
                    k = tl.load(
                        key_base
                        + block_id * stride_kb
                        + slot_idx * stride_ks
                        + d_offs * stride_kd,
                        mask=dmask,
                    )
                    v = tl.load(
                        value_base
                        + block_id * stride_vb
                        + slot_idx * stride_vs
                        + d_offs * stride_vd,
                        mask=dmask,
                    )
                    tl.store(key_save_ptr + d_offs * stride_kd, k, mask=dmask)
                    tl.store(value_save_ptr + d_offs * stride_vd, v, mask=dmask)
                    pos += 1
                    if pos % block_size == 0:
                        next_block_id = tl.load(
                            target_block_table_ptr
                            + (pos // block_size) * stride_ttn
                            + batch_idx * stride_ttb
                        ).to(tl.int64)
                        key_save_ptr = key_base + next_block_id * stride_kb
                        value_save_ptr = value_base + next_block_id * stride_vb
                    else:
                        key_save_ptr = key_save_ptr + stride_ks
                        value_save_ptr = value_save_ptr + stride_vs


def compress_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    flag: torch.Tensor,
    block_table: torch.Tensor,
    target_block_table: torch.Tensor,
):
    """
    compress key and value to k_cache and v_cache

    Arguments:
        key: (num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)
        value: (num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)
        flag: (num_layers, batch_size, num_kv_heads, num_blocks_per_seq, block_size)
        block_table: (batch_size, num_blocks_per_seq)
        target_block_table: (batch_size, max_num_blocks_per_seq)
    """
    num_layers, _, block_size, num_kv_heads, head_dim = key.shape
    _, batch_size, _, max_num_blocks_per_seq, _ = flag.shape
    BLOCK_D = 128
    BLOCK_S = 64
    num_d_chunks = (head_dim + BLOCK_D - 1) // BLOCK_D
    num_target_pages = target_block_table.shape[1]
    if num_target_pages == 0:
        return

    scratch_budget = 256 * 1024 * 1024
    bytes_per_seq = (
        2 * num_target_pages * block_size * num_kv_heads * head_dim
        * key.element_size()
    )
    if bytes_per_seq > scratch_budget:
        grid = (batch_size * num_kv_heads * num_d_chunks, num_layers)
        compress_kv_sequential_kernel[grid](
            key,
            value,
            flag,
            block_table,
            target_block_table,
            **_strides(key, "ky", "kb", "ks", "kh", "kd"),
            **_strides(value, "vy", "vb", "vs", "vh", "vd"),
            **_strides(flag, "fy", "fz", "fh", "fb", "fs"),
            **_strides(block_table, "tb", "tn"),
            **_strides(target_block_table, "ttb", "ttn"),
            BLOCK_D=BLOCK_D,
            MODEL_D=head_dim,
            NUM_D_CHUNKS=num_d_chunks,
            block_size=block_size,
            batch_size=batch_size,
            max_num_blocks_per_seq=max_num_blocks_per_seq,
            num_warps=1,
        )
        return

    chunk_bs = max(
        1, min(batch_size, scratch_budget // max(bytes_per_seq, 1))
    )
    max_dest_tokens = num_target_pages * block_size
    scratch_k = torch.empty(
        (chunk_bs, max_dest_tokens, num_kv_heads, head_dim),
        dtype=key.dtype,
        device=key.device,
    )
    scratch_v = torch.empty_like(scratch_k)
    for b0 in range(0, batch_size, chunk_bs):
        b1 = min(b0 + chunk_bs, batch_size)
        bs = b1 - b0
        flag_chunk = flag[:, b0:b1]
        block_table_chunk = block_table[b0:b1]
        target_block_table_chunk = target_block_table[b0:b1]
        prefix = torch.empty(
            (num_layers, bs, num_kv_heads, max_num_blocks_per_seq + 1),
            dtype=torch.int32,
            device=key.device,
        )
        compress_kv_prefix_kernel[(bs * num_kv_heads, num_layers)](
            flag_chunk,
            block_table_chunk,
            prefix,
            **_strides(flag_chunk, "fy", "fz", "fh", "fb", "fs"),
            **_strides(block_table_chunk, "tb", "tn"),
            **_strides(prefix, "py", "pz", "ph", "pb"),
            BLOCK_S=BLOCK_S,
            block_size=block_size,
            max_num_blocks_per_seq=max_num_blocks_per_seq,
            batch_size=bs,
            num_warps=1,
        )
        scratch_k_chunk = scratch_k[:bs]
        scratch_v_chunk = scratch_v[:bs]
        for layer in range(num_layers):
            key_l = key[layer]
            value_l = value[layer]
            flag_l = flag_chunk[layer]
            prefix_l = prefix[layer]
            compress_kv_gather_kernel[
                (bs * num_kv_heads * num_d_chunks * max_num_blocks_per_seq,)
            ](
                key_l,
                value_l,
                flag_l,
                block_table_chunk,
                prefix_l,
                scratch_k_chunk,
                scratch_v_chunk,
                **_strides(key_l, "kb", "ks", "kh", "kd"),
                **_strides(value_l, "vb", "vs", "vh", "vd"),
                **_strides(flag_l, "fz", "fh", "fb", "fs"),
                **_strides(block_table_chunk, "tb", "tn"),
                **_strides(prefix_l, "pz", "ph", "pb"),
                **_strides(scratch_k_chunk, "skz", "skt", "skh", "skd"),
                **_strides(scratch_v_chunk, "svz", "svt", "svh", "svd"),
                BLOCK_D=BLOCK_D,
                MODEL_D=head_dim,
                NUM_D_CHUNKS=num_d_chunks,
                BLOCK_S=BLOCK_S,
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                max_num_blocks_per_seq=max_num_blocks_per_seq,
                num_warps=4,
            )
            compress_kv_scatter_kernel[
                (bs * num_kv_heads * num_d_chunks * num_target_pages,)
            ](
                key_l,
                value_l,
                target_block_table_chunk,
                prefix_l,
                scratch_k_chunk,
                scratch_v_chunk,
                **_strides(key_l, "kb", "ks", "kh", "kd"),
                **_strides(value_l, "vb", "vs", "vh", "vd"),
                **_strides(target_block_table_chunk, "ttb", "ttn"),
                **_strides(prefix_l, "pz", "ph", "pb"),
                **_strides(scratch_k_chunk, "skz", "skt", "skh", "skd"),
                **_strides(scratch_v_chunk, "svz", "svt", "svh", "svd"),
                BLOCK_D=BLOCK_D,
                MODEL_D=head_dim,
                NUM_D_CHUNKS=num_d_chunks,
                BLOCK_S=BLOCK_S,
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                max_num_blocks_per_seq=max_num_blocks_per_seq,
                num_target_pages=num_target_pages,
                num_warps=4,
            )
