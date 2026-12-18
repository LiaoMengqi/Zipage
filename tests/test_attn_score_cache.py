import pytest
import torch

from reference_attention_score import attention_score
from zipage.kernel.attn_score_cache import (
    attn_score_decode_step,
    attn_score_rows_apply,
    read_attn_scores,
)

cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="CUDA required")


def test_rows_scores_match_attention_score():
    torch.manual_seed(0)
    L, NB, BS, Hkv, Hq, D, QCL = 2, 8, 256, 4, 16, 256, 16
    k = torch.randn(L, NB, BS, Hkv, D, device="cuda", dtype=torch.bfloat16)
    block_table = torch.tensor([[2, 5, -9]], device="cuda", dtype=torch.int32)
    q = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    ref = attention_score(
        k,
        q.unsqueeze(1),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_table,
    )
    score_cache = torch.zeros(L, NB, BS, Hkv, device="cuda", dtype=torch.float32)
    rows = torch.arange(QCL, device="cuda", dtype=torch.int32)
    batches = torch.zeros(QCL, device="cuda", dtype=torch.int32)
    slots = torch.tensor(
        [2 * BS + BS - QCL + i for i in range(QCL)],
        device="cuda",
        dtype=torch.int32,
    )
    for layer in range(L):
        attn_score_rows_apply(
            q[layer],
            k[layer],
            score_cache[layer],
            block_table,
            block_table,
            rows,
            batches,
            slots,
            D ** -0.5,
            BS,
            BS - QCL,
        )
    out = read_attn_scores(score_cache, block_table, QCL, torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-4, rtol=2e-2)


def test_rows_scores_use_request_local_score_block_table():
    torch.manual_seed(3)
    L, NB, BS, Hkv, Hq, D, QCL = 1, 20, 64, 2, 8, 128, 8
    k = torch.randn(L, NB, BS, Hkv, D, device="cuda", dtype=torch.bfloat16)
    block_table = torch.tensor([[2, -6]], device="cuda", dtype=torch.int32)
    score_block_table = torch.tensor(
        [[15, -18]], device="cuda", dtype=torch.int32
    )
    q = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    score_cache = torch.zeros(L, NB, BS, Hkv, device="cuda", dtype=torch.float32)
    rows = torch.arange(QCL, device="cuda", dtype=torch.int32)
    batches = torch.zeros(QCL, device="cuda", dtype=torch.int32)
    slots = torch.tensor(
        [BS + BS - QCL + i for i in range(QCL)],
        device="cuda",
        dtype=torch.int32,
    )
    attn_score_rows_apply(
        q[0],
        k[0],
        score_cache[0],
        block_table,
        score_block_table,
        rows,
        batches,
        slots,
        D ** -0.5,
        BS,
        BS - QCL,
    )
    out = read_attn_scores(
        score_cache, score_block_table, QCL, torch.bfloat16
    )
    ref = attention_score(
        k,
        q.unsqueeze(1),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_table,
    )
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-4, rtol=2e-2)
    # The physical KV block's score slots were not written.
    assert torch.count_nonzero(score_cache[:, [2, 4]]) == 0


def test_decode_incremental_and_block_reset():
    torch.manual_seed(1)
    L, NB, BS, Hkv, Hq, D, QCL = 1, 10, 64, 2, 8, 128, 8
    k = torch.randn(L, NB, BS, Hkv, D, device="cuda", dtype=torch.bfloat16)
    # Two full blocks: physical pages 1 and 3.
    block_table = torch.tensor([[1, -5]], device="cuda", dtype=torch.int32)
    q = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    score_cache = torch.zeros(L, NB, BS, Hkv, device="cuda", dtype=torch.float32)

    # First block: full tail accumulation across decode steps.
    for i in range(QCL):
        logical = BS - QCL + i
        context_lens = torch.tensor([logical + 1], device="cuda", dtype=torch.int32)
        slot_mapping = torch.tensor([logical], device="cuda", dtype=torch.int32)
        attn_score_decode_step(
            q[:, i],
            k[0],
            score_cache[0],
            context_lens,
            block_table,
            block_table,
            slot_mapping,
            D ** -0.5,
            BS,
            BS - QCL,
        )
    first = read_attn_scores(score_cache, block_table, QCL, torch.bfloat16).clone()

    # Second block tail starts at logical BS + BS - QCL; first tail row resets
    # the whole context score cache before accumulating.
    block_table2 = torch.tensor([[1, -7]], device="cuda", dtype=torch.int32)
    q2 = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    for i in range(QCL):
        logical = BS + BS - QCL + i
        context_lens = torch.tensor([logical + 1], device="cuda", dtype=torch.int32)
        slot_mapping = torch.tensor([logical], device="cuda", dtype=torch.int32)
        attn_score_decode_step(
            q2[:, i],
            k[0],
            score_cache[0],
            context_lens,
            block_table2,
            block_table2,
            slot_mapping,
            D ** -0.5,
            BS,
            BS - QCL,
        )
    after = read_attn_scores(score_cache, block_table2, QCL, torch.bfloat16)
    ref = attention_score(
        k,
        q2.unsqueeze(1),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_table2,
    )
    torch.testing.assert_close(after.float(), ref.float(), atol=2e-4, rtol=2e-2)
    # First block's page got zeroed by the reset (not equal to stale values).
    assert not torch.equal(first[0, 0, 0, 0], after[0, 0, 0, 0])

    # Non-tail decode steps are a no-op.
    score_before = score_cache.clone()
    context_lens = torch.tensor([10], device="cuda", dtype=torch.int32)
    slot_mapping = torch.tensor([9], device="cuda", dtype=torch.int32)
    attn_score_decode_step(
        q2[:, 0],
        k[0],
        score_cache[0],
        context_lens,
        block_table2,
        block_table2,
        slot_mapping,
        D ** -0.5,
        BS,
        BS - QCL,
    )
    assert torch.equal(score_cache, score_before)
