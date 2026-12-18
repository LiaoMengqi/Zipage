"""Fast fused token sampling kernel.

Supports greedy decoding (temperature <= 0) and categorical sampling
(using the exponential-race / Gumbel-max trick, which is mathematically
equivalent to ``softmax(logits / temperature)`` sampling without needing
to materialize the full vocabulary probability vector).

Two-stage reduction keeps all SMs busy for large vocabularies (e.g.
Qwen3.5's 248k vocab) while remaining a few microseconds per token.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _sample_gumbel(seed, offset):
    """High-resolution Gumbel noise without an artificial upper truncation."""
    # tl.rand is float32 and has ~24 mantissa bits near 1.  Combining two
    # independent uniforms in float64 gives ~48 bits of resolution, allowing
    # low-probability logits (>19 below the max) to remain reachable.
    u1 = tl.rand(seed, offset).to(tl.float64)
    u2 = tl.rand(seed ^ 12345, offset).to(tl.float64)
    u = u1 + u2 * 5.960464477539063e-08  # 2^-24
    u = tl.maximum(u, 1.0e-30)
    return (-tl.log(-tl.log(u))).to(tl.float32)


@triton.jit
def _sample_partial_kernel(
    logits_ptr,
    temps_ptr,
    part_val_ptr,
    part_idx_ptr,
    V,
    seed,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    logits = tl.load(
        logits_ptr + row * V + offs, mask=mask, other=-float("inf")
    ).to(tl.float32)
    temp = tl.load(temps_ptr + row).to(tl.float32)
    # Gumbel-max: argmax_i(logits_i / temp + Gumbel_i) is an exact
    # categorical sample for temp > 0.  For greedy (temp <= eps) use logits.
    use_greedy = temp <= 1e-8
    safe_temp = tl.where(use_greedy, 1.0, temp)
    gumbel = _sample_gumbel(seed, row * V + offs)
    score = tl.where(use_greedy, logits, logits / safe_temp + gumbel)
    score = tl.where(mask, score, -float("inf"))
    max_val = tl.max(score, axis=0)
    # argmax with deterministic lowest-index tie break
    is_max = score == max_val
    local = tl.min(tl.where(is_max, offs, V), axis=0)
    tl.store(part_val_ptr + row * tl.num_programs(1) + blk, max_val)
    tl.store(part_idx_ptr + row * tl.num_programs(1) + blk, local.to(tl.int64))


@triton.jit
def _sample_partial_kernel_seedptr(
    logits_ptr,
    temps_ptr,
    seed_ptr,
    part_val_ptr,
    part_idx_ptr,
    V,
    STEP: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    seed = tl.load(seed_ptr)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    logits = tl.load(
        logits_ptr + row * V + offs, mask=mask, other=-float("inf")
    ).to(tl.float32)
    temp = tl.load(temps_ptr + row).to(tl.float32)
    use_greedy = temp <= 1e-8
    safe_temp = tl.where(use_greedy, 1.0, temp)
    # Distinct draft steps must consume independent Gumbel noise; including
    # the step in the counter gives every (step, row, vocab) a unique offset.
    offset = (STEP * MAX_BATCH + row) * V + offs
    gumbel = _sample_gumbel(seed, offset)
    score = tl.where(use_greedy, logits, logits / safe_temp + gumbel)
    score = tl.where(mask, score, -float("inf"))
    max_val = tl.max(score, axis=0)
    is_max = score == max_val
    local = tl.min(tl.where(is_max, offs, V), axis=0)
    tl.store(part_val_ptr + row * tl.num_programs(1) + blk, max_val)
    tl.store(part_idx_ptr + row * tl.num_programs(1) + blk, local.to(tl.int64))


@triton.jit
def _sample_reduce_kernel(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < NUM_BLOCKS
    vals = tl.load(
        part_val_ptr + row * NUM_BLOCKS + offs, mask=mask, other=-float("inf")
    )
    idx = tl.load(part_idx_ptr + row * NUM_BLOCKS + offs, mask=mask, other=0)
    max_val = tl.max(vals, axis=0)
    is_max = vals == max_val
    # pick smallest token index among tied block maxima
    cand = tl.where(is_max, idx, 1 << 62)
    best = tl.min(cand, axis=0)
    tl.store(out_ptr + row, best)


def sample_logits(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    seed: int = 0,
    out: torch.Tensor | None = None,
    part_val: torch.Tensor | None = None,
    part_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token per row from [B, V] logits.

    ``temperatures`` has shape [B]; values <= 1e-8 select greedy argmax.
    Returns int64 token ids of shape [B].
    """
    rows, vocab = logits.shape
    if not _use_triton(logits):
        scores = logits.float()
        out = []
        for row in range(rows):
            t = float(temperatures[row].item())
            if t <= 1e-8:
                out.append(int(torch.argmax(scores[row]).item()))
            else:
                g = torch.empty_like(scores[row]).exponential_(1).clamp_min_(1e-10)
                out.append(int(torch.argmax(scores[row] / t - torch.log(g)).item()))
        return torch.tensor(out, dtype=torch.int64, device=logits.device)

    logits = logits.contiguous()
    block = 4096
    num_blocks = triton.cdiv(vocab, block)
    if out is None or out.shape[0] != rows:
        out = torch.empty((rows,), dtype=torch.int64, device=logits.device)
    if part_val is None or part_val.shape != (rows, num_blocks):
        part_val = torch.empty(
            (rows, num_blocks), dtype=torch.float32, device=logits.device
        )
        part_idx = torch.empty(
            (rows, num_blocks), dtype=torch.int64, device=logits.device
        )
    elif part_idx is None or part_idx.shape != (rows, num_blocks):
        part_idx = torch.empty(
            (rows, num_blocks), dtype=torch.int64, device=logits.device
        )
    _sample_partial_kernel[(rows, num_blocks)](
        logits,
        temperatures,
        part_val,
        part_idx,
        vocab,
        seed,
        BLOCK=block,
        num_warps=8,
    )
    block_n = triton.next_power_of_2(max(num_blocks, 1))
    _sample_reduce_kernel[(rows,)](
        part_val,
        part_idx,
        out,
        NUM_BLOCKS=num_blocks,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
