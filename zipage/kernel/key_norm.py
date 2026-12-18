import triton
import triton.language as tl
import torch
from zipage.kernel.utils import _strides, get_padded_headsize


@triton.jit
def norm_kernel(
    key_cache_ptr,
    key_norm_ptr,
    block_table_ptr,
    stride_ky:tl.int64,
    stride_kb,
    stride_kl,
    stride_kh,
    stride_kd,
    stride_ny:tl.int64,
    stride_nz,
    stride_nh,
    stride_nb,
    stride_nl,
    stride_tz,
    stride_tb,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    max_num_blocks_per_seq: tl.int32,
    block_size: tl.constexpr,
    batch_size: tl.int32,
    head_dim: tl.constexpr,
    norm_epsilon: tl.float32,
):
    pid = tl.program_id(0)
    layer_id = tl.program_id(1)
    batch_idx = pid % batch_size
    rem = pid // batch_size
    head_idx = rem // max_num_blocks_per_seq
    block_idx = rem % max_num_blocks_per_seq
    block_id = tl.load(
        block_table_ptr + batch_idx * stride_tz + block_idx * stride_tb
    ).to(tl.int64)
    if not block_id == -1:
        if block_id < 0:
            block_id = -block_id - 2
        offs_s = tl.arange(0, BLOCK_S)
        for block_offset in range(0, block_size, BLOCK_S):
            rows = block_offset + offs_s
            rm = rows < block_size
            sq_sum = tl.zeros((BLOCK_S,), dtype=tl.float32)
            for d_offset in range(0, head_dim, BLOCK_D):
                offs_d = d_offset + tl.arange(0, BLOCK_D)
                dmask = offs_d < head_dim
                key = tl.load(
                    key_cache_ptr
                    + block_id * stride_kb
                    + head_idx * stride_kh
                    + layer_id * stride_ky
                    + rows[:, None] * stride_kl
                    + offs_d[None, :] * stride_kd,
                    mask=rm[:, None] & dmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sq_sum += tl.sum(key * key, axis=1)
            norm_val = tl.sqrt(sq_sum)
            norm_val = tl.maximum(norm_val, norm_epsilon)
            tl.store(
                key_norm_ptr
                + batch_idx * stride_nz
                + head_idx * stride_nh
                + block_idx * stride_nb
                + layer_id * stride_ny
                + rows * stride_nl,
                norm_val.to(key_norm_ptr.dtype.element_ty),
                mask=rm,
            )


def key_norm(
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    norm_epsilon: float = 1e-6,
):
    """
    Calculate the norm of the key cache.
    Args:
        key_cache: (num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)
        block_table: (batch_size, max_num_blocks_per_seq)
        last_block: (batch_size)
    Returns:
        key_norm: (num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq , block_size)
    """
    BLOCK_S = 64
    BLOCK_D = 64

    num_layers, _, block_size, num_kv_heads, head_dim = key_cache.shape
    batch_size, max_num_blocks_per_seq = block_table.shape

    key_norm = torch.full(
        (num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq, block_size),
        norm_epsilon,
        device=key_cache.device,
        dtype=key_cache.dtype,
    )
    grid = (batch_size * num_kv_heads * (max_num_blocks_per_seq), num_layers)

    norm_kernel[grid](
        key_cache,
        key_norm,
        block_table,
        **_strides(key_cache, "ky", "kb", "kl", "kh", "kd"),
        **_strides(key_norm, "ny", "nz", "nh", "nb", "nl"),
        **_strides(block_table, "tz", "tb"),
        max_num_blocks_per_seq=max_num_blocks_per_seq,
        BLOCK_S=BLOCK_S,
        BLOCK_D=BLOCK_D,
        block_size=block_size,
        batch_size=batch_size,
        head_dim=head_dim,
        norm_epsilon=norm_epsilon,
        num_warps=4,
    )
    return key_norm
