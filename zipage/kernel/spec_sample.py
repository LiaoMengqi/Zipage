"""GPU helpers for lossless stochastic speculative sampling.

When the target decodes with temperature > 0, draft tokens are sampled from
the MTP distribution at the same temperature and verified with standard
speculative-sampling accept/residual rules:

  accept x ~ q with probability min(1, p(x)/q(x));
  on rejection sample from normalized max(0, p - q).

All large-vocab operations stay on GPU; only tiny per-position scalars/tokens
are copied to host.
"""

import triton
import triton.language as tl
import torch

from zipage.kernel.sampling import _sample_reduce_kernel


@triton.jit
def _lse_partial_kernel(
    logits_ptr,
    temps_ptr,
    part_max_ptr,
    part_sum_ptr,
    V,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    temp = tl.load(temps_ptr + row).to(tl.float32)
    inv_t = 1.0 / tl.maximum(temp, 1e-8)
    x = tl.load(
        logits_ptr + row * V + offs, mask=mask, other=-float("inf")
    ).to(tl.float32)
    m = tl.max(x, axis=0)
    s = tl.sum(tl.exp((x - m) * inv_t), axis=0)
    nblk = tl.num_programs(1)
    tl.store(part_max_ptr + row * nblk + blk, m)
    tl.store(part_sum_ptr + row * nblk + blk, s)


@triton.jit
def _lse_reduce_kernel(
    part_max_ptr,
    part_sum_ptr,
    temps_ptr,
    out_max_ptr,
    out_logsum_ptr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < NUM_BLOCKS
    maxs = tl.load(part_max_ptr + row * NUM_BLOCKS + offs, mask=mask, other=-float("inf"))
    sums = tl.load(part_sum_ptr + row * NUM_BLOCKS + offs, mask=mask, other=0.0)
    m = tl.max(maxs, axis=0)
    temp = tl.load(temps_ptr + row).to(tl.float32)
    inv_t = 1.0 / tl.maximum(temp, 1e-8)
    total = tl.sum(sums * tl.exp((maxs - m) * inv_t), axis=0)
    tl.store(out_max_ptr + row, m)
    tl.store(out_logsum_ptr + row, tl.log(tl.maximum(total, 1e-30)))


@triton.jit
def _spec_ratio_kernel(
    t_logits_ptr,
    d_logits_ptr,
    p_max_ptr,
    p_logsum_ptr,
    q_max_ptr,
    q_logsum_ptr,
    p_temps_ptr,
    q_temps_ptr,
    draft_tokens_ptr,
    draft_local_tokens_ptr,
    ratio_ptr,
    T,
    B,
    k,
    max_batch,
    max_T,
    V,
    W,
    USE_MAP: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.program_id(1)
    tok = tl.load(draft_tokens_ptr + i * max_T + j)
    if USE_MAP:
        local = tl.load(draft_local_tokens_ptr + i * max_T + j)
    else:
        local = tok
    p_row = i * T + j
    q_row = j * max_batch + i
    pt = tl.load(p_temps_ptr + p_row).to(tl.float32)
    qt = tl.load(q_temps_ptr + i).to(tl.float32)
    lp = (
        (
            tl.load(t_logits_ptr + p_row * V + tok).to(tl.float32)
            - tl.load(p_max_ptr + p_row)
        )
        / tl.maximum(pt, 1e-8)
        - tl.load(p_logsum_ptr + p_row)
    )
    lq = (
        (
            tl.load(d_logits_ptr + q_row * W + local).to(tl.float32)
            - tl.load(q_max_ptr + j * B + i)
        )
        / tl.maximum(qt, 1e-8)
        - tl.load(q_logsum_ptr + j * B + i)
    )
    tl.store(ratio_ptr + i * k + j, lp - lq)


@triton.jit
def _resid_partial_kernel(
    t_logits_ptr,
    d_logits_ptr,
    p_max_ptr,
    p_logsum_ptr,
    q_max_ptr,
    q_logsum_ptr,
    p_temps_ptr,
    q_temps_ptr,
    inv_map_ptr,
    part_val_ptr,
    part_idx_ptr,
    T,
    B,
    k,
    max_batch,
    V,
    W,
    seed,
    BLOCK: tl.constexpr,
    USE_MAP: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    i = row // k
    j = row % k
    p_row = i * T + j
    q_row = j * max_batch + i
    pt = tl.load(p_temps_ptr + p_row).to(tl.float32)
    qt = tl.load(q_temps_ptr + i).to(tl.float32)
    inv_tp = 1.0 / tl.maximum(pt, 1e-8)
    inv_tq = 1.0 / tl.maximum(qt, 1e-8)
    max_p = tl.load(p_max_ptr + p_row)
    logsum_p = tl.load(p_logsum_ptr + p_row)
    max_q = tl.load(q_max_ptr + j * B + i)
    logsum_q = tl.load(q_logsum_ptr + j * B + i)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    if USE_MAP:
        local = tl.load(inv_map_ptr + offs, mask=mask, other=-1)
        qmask = local >= 0
        qpos = tl.where(qmask, local, 0)
    else:
        qmask = offs < W
        qpos = offs
    pv = tl.load(
        t_logits_ptr + p_row * V + offs, mask=mask, other=-float("inf")
    ).to(tl.float32)
    qv = tl.load(
        d_logits_ptr + q_row * W + qpos,
        mask=qmask,
        other=-float("inf"),
    ).to(tl.float32)
    p = tl.exp((pv - max_p) * inv_tp - logsum_p)
    q = tl.where(
        qmask, tl.exp((qv - max_q) * inv_tq - logsum_q), 0.0
    )
    diff = p - q
    u = tl.rand(seed, row * V + offs)
    u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)
    gumbel = -tl.log(-tl.log(u))
    score = tl.where(diff > 0.0, tl.log(tl.maximum(diff, 1e-38)) + gumbel, -float("inf"))
    score = tl.where(mask, score, -float("inf"))
    max_val = tl.max(score, axis=0)
    is_max = score == max_val
    local = tl.min(tl.where(is_max, offs, V), axis=0)
    nblk = tl.num_programs(1)
    tl.store(part_val_ptr + row * nblk + blk, max_val)
    tl.store(part_idx_ptr + row * nblk + blk, local.to(tl.int64))


def _lse_rows(
    logits: torch.Tensor,
    temps: torch.Tensor,
    out_max: torch.Tensor,
    out_logsum: torch.Tensor,
    part_max: torch.Tensor,
    part_sum: torch.Tensor,
    rows: int,
):
    num_blocks = part_max.shape[1]
    logits_2d = logits.view(-1, logits.shape[-1])
    _lse_partial_kernel[(rows, num_blocks)](
        logits_2d,
        temps,
        part_max,
        part_sum,
        logits_2d.shape[1],
        BLOCK=4096,
        num_warps=8,
    )
    block_n = triton.next_power_of_2(max(num_blocks, 1))
    _lse_reduce_kernel[(rows,)](
        part_max,
        part_sum,
        temps,
        out_max,
        out_logsum,
        NUM_BLOCKS=num_blocks,
        BLOCK_N=block_n,
        num_warps=4,
    )


def _workspace_vector(ws, key, rows, device):
    value = ws.get(key)
    if (
        value is None
        or value.numel() < rows
        or value.device != device
    ):
        value = torch.empty(rows, dtype=torch.float32, device=device)
        ws[key] = value
    return value


def spec_verify_sample(
    target_logits: torch.Tensor,
    target_temps: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_temps: torch.Tensor,
    draft_tokens: torch.Tensor,
    B: int,
    k: int,
    T: int,
    max_batch: int,
    ws: dict,
    seed: int,
    draft_local_tokens: torch.Tensor | None = None,
    inv_map: torch.Tensor | None = None,
):
    """Compute per-position log(p(draft)/q(draft)) and residual tokens.

    target_logits: [B*T, V]; target_temps: [B*T] (row temperature);
    draft_logits: [max_T*max_batch, V] (step-major); draft_temps: [max_batch];
    draft_tokens: [max_batch, max_T].  Returns sliced GPU tensors
    ``(ratio_gpu[:B*k], resid_gpu[:B*k])``.
    """
    V = target_logits.shape[1]
    W = draft_logits.shape[1]
    rows_t = B * T
    rows_d = B * k
    max_T = draft_logits.shape[0] // max_batch
    _lse_rows(
        target_logits[:rows_t],
        target_temps[:rows_t],
        _workspace_vector(ws, "p_max", rows_t, target_logits.device),
        _workspace_vector(ws, "p_logsum", rows_t, target_logits.device),
        ws["p_part_max"],
        ws["p_part_sum"],
        rows_t,
    )
    if B == max_batch:
        active_draft_logits = draft_logits[:rows_d]
        active_draft_temps = ws["draft_temps_full"][:rows_d]
    else:
        device = draft_logits.device
        step_idx = torch.arange(k, device=device, dtype=torch.int64)
        batch_idx = torch.arange(B, device=device, dtype=torch.int64)
        active_rows = (
            step_idx[:, None] * max_batch + batch_idx[None, :]
        ).reshape(-1)
        active_draft_logits = draft_logits.index_select(0, active_rows)
        active_draft_temps = ws["draft_temps_full"].index_select(0, active_rows)
    _lse_rows(
        active_draft_logits,
        active_draft_temps,
        _workspace_vector(ws, "q_max", rows_d, draft_logits.device),
        _workspace_vector(ws, "q_logsum", rows_d, draft_logits.device),
        ws["q_part_max"],
        ws["q_part_sum"],
        rows_d,
    )
    ratio = ws["ratio"]
    use_map = draft_local_tokens is not None and inv_map is not None
    _spec_ratio_kernel[(B, k)](
        target_logits,
        draft_logits,
        _workspace_vector(ws, "p_max", rows_t, target_logits.device),
        _workspace_vector(ws, "p_logsum", rows_t, target_logits.device),
        _workspace_vector(ws, "q_max", rows_d, target_logits.device),
        _workspace_vector(ws, "q_logsum", rows_d, target_logits.device),
        target_temps,
        draft_temps,
        draft_tokens,
        draft_local_tokens if use_map else draft_tokens,
        ratio,
        T,
        B,
        k,
        max_batch,
        max_T,
        V,
        W,
        USE_MAP=use_map,
        num_warps=1,
    )
    rows_r = B * k
    r_val = ws["r_part_val"]
    r_idx = ws["r_part_idx"]
    num_blocks = r_val.shape[1]
    _resid_partial_kernel[(rows_r, num_blocks)](
        target_logits,
        draft_logits,
        _workspace_vector(ws, "p_max", rows_t, target_logits.device),
        _workspace_vector(ws, "p_logsum", rows_t, target_logits.device),
        _workspace_vector(ws, "q_max", rows_d, target_logits.device),
        _workspace_vector(ws, "q_logsum", rows_d, target_logits.device),
        target_temps,
        draft_temps,
        inv_map if use_map else ws["p_lse"],
        r_val,
        r_idx,
        T,
        B,
        k,
        max_batch,
        V,
        W,
        seed,
        BLOCK=4096,
        USE_MAP=use_map,
        num_warps=8,
    )
    resid = ws["resid"]
    block_n = triton.next_power_of_2(max(num_blocks, 1))
    _sample_reduce_kernel[(rows_r,)](
        r_val,
        r_idx,
        resid,
        NUM_BLOCKS=num_blocks,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return ratio[:rows_r], resid[:rows_r]
