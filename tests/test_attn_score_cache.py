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


def test_read_attn_scores_normalizes_current_segment_by_visible_queries():
    L, NB, BS, Hkv, QCL = 1, 8, 64, 2, 8
    block_table = torch.tensor([[2, 5, -9]], device="cuda", dtype=torch.int32)
    score_cache = torch.ones(
        L, NB, BS, Hkv, device="cuda", dtype=torch.float32
    )
    out = read_attn_scores(score_cache, block_table, QCL, torch.float32)
    # Older blocks and the pre-window prefix of the last block are visible to
    # all QCL tail queries.
    old_scores = torch.full((BS,), 1.0 / QCL, device="cuda")
    assert torch.allclose(out[0, 0, 0, 0], old_scores)
    assert torch.allclose(out[0, 0, 0, 1], old_scores)
    assert torch.allclose(
        out[0, 0, 0, 2, : BS - QCL], old_scores[: BS - QCL]
    )
    # The last QCL keys are only visible from their own slot onward.
    tail = torch.arange(QCL, 0, -1, dtype=torch.float32, device="cuda")
    assert torch.allclose(out[0, 0, 0, 2, BS - QCL :], 1.0 / tail)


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


def test_shared_kv_rows_keep_scores_isolated_and_reset_only_own_slots():
    torch.manual_seed(4)
    L, NB, BS, Hkv, Hq, D, QCL = 1, 24, 64, 2, 8, 128, 8
    k = torch.randn(L, NB, BS, Hkv, D, device="cuda", dtype=torch.bfloat16)
    # Both requests read the same physical KV blocks 2 and 4.
    block_tables = torch.tensor(
        [[2, -6], [2, -6]], device="cuda", dtype=torch.int32
    )
    # A owns score slots 15/16; B owns 17/18.
    score_tables = torch.tensor(
        [[15, -18], [17, -20]], device="cuda", dtype=torch.int32
    )
    q_a = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    q_b = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    q = torch.cat([q_a[0], q_b[0]], dim=0)
    rows = torch.arange(2 * QCL, device="cuda", dtype=torch.int32)
    batches = torch.tensor(
        [0] * QCL + [1] * QCL, device="cuda", dtype=torch.int32
    )
    slots = torch.tensor(
        [BS + BS - QCL + i for i in range(QCL)] * 2,
        device="cuda",
        dtype=torch.int32,
    )
    score_cache = torch.zeros(L, NB, BS, Hkv, device="cuda", dtype=torch.float32)
    attn_score_rows_apply(
        q,
        k[0],
        score_cache[0],
        block_tables,
        score_tables,
        rows,
        batches,
        slots,
        D ** -0.5,
        BS,
        BS - QCL,
    )
    out_a = read_attn_scores(
        score_cache, score_tables[:1], QCL, torch.bfloat16
    ).clone()
    out_b = read_attn_scores(
        score_cache, score_tables[1:], QCL, torch.bfloat16
    ).clone()
    ref_a = attention_score(
        k,
        q_a.unsqueeze(1),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_tables[:1],
    )
    ref_b = attention_score(
        k,
        q_b.unsqueeze(1),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_tables[1:],
    )
    torch.testing.assert_close(out_a.float(), ref_a.float(), atol=2e-4, rtol=2e-2)
    torch.testing.assert_close(out_b.float(), ref_b.float(), atol=2e-4, rtol=2e-2)
    # Scores live only in sidecar slots; physical KV-indexed slots stay untouched.
    assert torch.count_nonzero(score_cache[:, [2, 4]]) == 0

    # A new query tail for B resets only B's slots. A's scores must remain exact.
    q_b2 = torch.randn(L, QCL, Hq, D, device="cuda", dtype=torch.bfloat16)
    attn_score_rows_apply(
        q_b2[0],
        k[0],
        score_cache[0],
        block_tables[1:],
        score_tables[1:],
        torch.arange(QCL, device="cuda", dtype=torch.int32),
        torch.zeros(QCL, device="cuda", dtype=torch.int32),
        slots[:QCL],
        D ** -0.5,
        BS,
        BS - QCL,
    )
    out_a_after = read_attn_scores(
        score_cache, score_tables[:1], QCL, torch.bfloat16
    )
    torch.testing.assert_close(out_a_after.float(), out_a.float(), atol=0, rtol=0)
    ref_b2 = attention_score(
        k,
        q_b2.unsqueeze(1),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        block_tables[1:],
    )
    out_b2 = read_attn_scores(
        score_cache, score_tables[1:], QCL, torch.bfloat16
    )
    torch.testing.assert_close(out_b2.float(), ref_b2.float(), atol=2e-4, rtol=2e-2)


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
