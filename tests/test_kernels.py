import math

import pytest
import torch

cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="CUDA required")

from reference_attention_score import attention_score
from zipage.kernel.compress_kv import compress_kv
from zipage.kernel.compress_score import compress_score
from zipage.kernel.key_norm import key_norm
from zipage.kernel.lightning_redudancy_score import lightning_redudancy_score
from zipage.kernel.raw_redudancy_score import raw_redudancy_score
from zipage.kernel.utils import topk_mask


def _decode_block_id(block_id: int) -> int:
    return -block_id - 2 if block_id < 0 else block_id


def ref_key_norm(key_cache, block_table, eps=1e-6):
    num_layers, _, block_size, num_kv_heads, _ = key_cache.shape
    batch_size, max_blocks = block_table.shape
    out = torch.full(
        (num_layers, batch_size, num_kv_heads, max_blocks, block_size),
        eps,
        dtype=key_cache.dtype,
        device=key_cache.device,
    )
    for b in range(batch_size):
        for m in range(max_blocks):
            raw = int(block_table[b, m].item())
            if raw == -1:
                continue
            bid = _decode_block_id(raw)
            norm = torch.linalg.vector_norm(
                key_cache[:, bid].float(), dim=-1
            ).clamp(min=eps).to(key_cache.dtype)
            out[:, b, :, m, :] = norm.permute(0, 2, 1)
    return out


def test_key_norm_padded_head_dim_and_zero_norm():
    torch.manual_seed(0)
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 6, 64, 2, 96
    key_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    key_cache[0, 0, 0, 0] = 0  # exercise epsilon clamp
    key_cache[1, 2, 5, 1] = 0
    block_table = torch.tensor([[0, 2, -4], [3, -1, -1]], device="cuda", dtype=torch.int32)
    out = key_norm(key_cache, block_table, norm_epsilon=1e-6)
    ref = ref_key_norm(key_cache, block_table, 1e-6)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
    assert out[0, 0, 0, 0, 0].item() == pytest.approx(1e-6, abs=1e-7)
    # padded block table entries keep epsilon
    assert out[:, 1, :, 1, :].eq(1e-6).all()


def ref_lightning(key_cache, block_table, threshold=0.5, temperature=1.0):
    num_layers, _, block_size, num_kv_heads, head_dim = key_cache.shape
    batch_size, max_blocks = block_table.shape
    scores = torch.full(
        (num_layers, batch_size, num_kv_heads, max_blocks, block_size),
        float("-inf"), device="cuda", dtype=torch.float32,
    )
    norm = ref_key_norm(key_cache.float(), block_table).float()
    for b in range(batch_size):
        for m in range(max_blocks):
            raw = int(block_table[b, m].item())
            if raw == -1:
                continue
            bid = _decode_block_id(raw)
            for l in range(num_layers):
                for h in range(num_kv_heads):
                    k = key_cache[l, bid, :, h, :].float()
                    k = k / norm[l, b, h, m, :, None]
                    sim = k @ k.T
                    sim.fill_diagonal_(0.0)
                    mask = sim > threshold
                    idx = torch.arange(block_size, device="cuda")[:, None].expand_as(sim)
                    max_idx = torch.where(mask, idx, torch.full_like(idx, -1)).max(dim=1, keepdim=True).values
                    sim = torch.where(idx == max_idx, torch.zeros_like(sim), sim)
                    scores[l, b, h, m] = sim.sum(dim=-1)
    flat = scores.view(num_layers, batch_size, num_kv_heads, -1)
    logits = flat.clone()
    flat = flat / (temperature * block_size)
    flat = torch.softmax(flat - flat.max(dim=-1, keepdim=True).values, dim=-1)
    return logits, flat.view_as(scores)


def test_lightning_redundancy_padded_head_dim_and_validation():
    torch.manual_seed(1)
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 1, 5, 64, 1, 96
    key_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    block_table = torch.tensor([[0, -3]], device="cuda", dtype=torch.int32)
    logits, score = lightning_redudancy_score(
        key_cache, block_table, threshold=0.5, temperature=0.4, return_logits=True
    )
    ref_logits, ref_score = ref_lightning(key_cache, block_table, 0.5, 0.4)
    torch.testing.assert_close(score, ref_score, atol=2e-2, rtol=2e-2)
    assert torch.isfinite(score).all()
    with pytest.raises(AssertionError):
        lightning_redudancy_score(key_cache, block_table, temperature=0.0)


def ref_raw(key_cache, block_table, threshold=0.5, temperature=1.0):
    num_layers, _, block_size, num_kv_heads, head_dim = key_cache.shape
    batch_size, max_blocks = block_table.shape
    norm = ref_key_norm(key_cache.float(), block_table).float()
    out = torch.zeros(
        (num_layers, batch_size, num_kv_heads, max_blocks * block_size),
        device="cuda", dtype=torch.float32,
    )
    for b in range(batch_size):
        keys = []
        valid_block_mask = []
        for m in range(max_blocks):
            raw = int(block_table[b, m].item())
            if raw == -1:
                continue
            bid = _decode_block_id(raw)
            valid_block_mask.extend([True] * block_size)
            keys.append(key_cache[:, bid].float())
        seq_len = len(keys) * block_size
        k = torch.cat(keys, dim=1)  # [L, seq, H, D]
        for l in range(num_layers):
            for h in range(num_kv_heads):
                kh = k[l, :, h, :]
                nh = norm[l, b, h, :].sum(dim=0).reshape(-1, 1) if False else None
                # build matching norm in sequence order
                norms = []
                for m in range(max_blocks):
                    raw = int(block_table[b, m].item())
                    if raw == -1:
                        continue
                    norms.append(norm[l, b, h, m])
                nh = torch.cat(norms, dim=0).unsqueeze(-1)
                cur = kh / nh
                sim = cur @ cur.T
                sim.fill_diagonal_(0.0)
                mask = sim > threshold
                idx = torch.arange(seq_len, device="cuda")[:, None].expand_as(sim)
                max_idx = torch.where(mask, idx, torch.full_like(idx, -1)).max(dim=1, keepdim=True).values
                sim = torch.where(idx == max_idx, torch.zeros_like(sim), sim)
                score = sim.sum(dim=-1)
                out[l, b, h, :seq_len] = score
    out = out.view(num_layers, batch_size, num_kv_heads, max_blocks, block_size)
    invalid = block_table == -1
    if invalid.any():
        mask = invalid[None, :, None, :, None].expand_as(out)
        out = out.masked_fill(mask, float("-inf"))
    logits = out.reshape(num_layers, batch_size, num_kv_heads, -1).clone()
    seq_lens = (block_table != -1).sum(dim=-1).to(torch.float32) * block_size
    normed = out.reshape(num_layers, batch_size, num_kv_heads, -1)
    normed = normed / (temperature * seq_lens.view(1, batch_size, 1, 1))
    probs = torch.softmax(normed - normed.max(dim=-1, keepdim=True).values, dim=-1)
    probs = probs.view(num_layers, batch_size, num_kv_heads, max_blocks, block_size)
    probs = torch.where(out == float("-inf"), torch.zeros_like(probs), probs)
    return logits.view(num_layers, batch_size, num_kv_heads, max_blocks, block_size), probs


def test_raw_redundancy_padded_head_dim_and_batch_broadcast():
    torch.manual_seed(2)
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 1, 5, 64, 1, 96
    key_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    block_table = torch.tensor(
        [[0, -3], [2, -1]], device="cuda", dtype=torch.int32
    )
    # second sequence has one valid block and one padding block
    logits, score = raw_redudancy_score(
        key_cache, block_table, threshold=0.5, temperature=0.4, return_logits=True
    )
    ref_logits, ref_score = ref_raw(key_cache, block_table, 0.5, 0.4)
    assert logits.shape == (1, 2, 1, 2 * block_size)
    torch.testing.assert_close(
        logits.view_as(ref_logits), ref_logits, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(score, ref_score, atol=2e-2, rtol=2e-2)
    assert torch.isfinite(score).all()
    # valid entries should be normalized probability
    total_prob = score.sum(dim=(-2, -1))
    torch.testing.assert_close(total_prob, torch.ones_like(total_prob), atol=1e-5, rtol=1e-5)
    with pytest.raises(AssertionError):
        raw_redudancy_score(key_cache, block_table, temperature=0.0)


def test_raw_redundancy_accumulates_fp16_keys_in_float32():
    torch.manual_seed(4)
    key_cache = torch.randn(
        1, 4, 64, 1, 32, device="cuda", dtype=torch.float16
    )
    block_table = torch.tensor(
        [[0, 1, -1]], device="cuda", dtype=torch.int32
    )
    logits, score = raw_redudancy_score(
        key_cache,
        block_table,
        threshold=2.0,
        return_logits=True,
    )
    assert logits.dtype == torch.float32
    assert score.dtype == torch.float32
    assert torch.isfinite(score).all()


def test_warmup_redundancy_global_score_receives_five_dimensional_scores(
    monkeypatch,
):
    from types import SimpleNamespace
    from zipage.engine import model_runner as mr

    calls = []
    monkeypatch.setattr(mr, "attn_score_rows_apply", lambda *a, **k: None)
    monkeypatch.setattr(mr, "attn_score_decode_step", lambda *a, **k: None)
    monkeypatch.setattr(mr, "read_attn_scores", lambda *a, **k: None)
    monkeypatch.setattr(mr, "window_mask", lambda *a, **k: None)
    monkeypatch.setattr(mr, "topk_mask", lambda *a, **k: None)
    monkeypatch.setattr(mr, "raw_redudancy_score", lambda *a, **k: None)
    monkeypatch.setattr(mr, "compress_kv", lambda *a, **k: None)
    monkeypatch.setattr(mr, "compress_score", lambda *a, **k: None)
    monkeypatch.setattr(
        mr,
        "global_score",
        lambda scores, *a, **k: calls.append(scores.ndim) or scores,
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(
            hf_config=SimpleNamespace(
                dtype=torch.bfloat16,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                hidden_size=32,
            )
        ),
        world_size=1,
        block_size=16,
        score_window_tokens=4,
        use_redundancy=True,
        use_global_score=True,
        lightning_redundancy=False,
        redundancy_temperature=0.4,
        decay_factor=0.8,
    )
    mr.ModelRunner.warmup_kernel_jit(runner)
    assert calls == [5, 5]


def test_compress_kv_and_score_compaction():
    torch.manual_seed(3)
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 1, 14, 64, 2, 96
    batch_size, max_blocks = 2, 3
    key_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    value_cache = torch.randn_like(key_cache)
    score_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads,
        device="cuda", dtype=torch.float32,
    )
    block_table = torch.tensor(
        [[0, 1, -4], [5, 6, -9]], device="cuda", dtype=torch.int32
    )
    target_table = torch.tensor(
        [[8, 9, 10], [11, 12, 13]], device="cuda", dtype=torch.int32
    )
    # valid source blocks = 3, keep 2 blocks worth of tokens
    rand_scores = torch.randn(
        num_layers, batch_size, num_kv_heads, max_blocks, block_size, device="cuda"
    )
    flag = topk_mask(rand_scores.view(num_layers, batch_size, num_kv_heads, -1), block_size * 2)
    flag = flag.view(num_layers, batch_size, num_kv_heads, max_blocks, block_size)

    key_before = key_cache.clone()
    val_before = value_cache.clone()
    score_before = score_cache.clone()
    compress_kv(key_cache, value_cache, flag, block_table, target_table)
    compress_score(score_cache, flag, block_table, target_table)

    # build expected compacted buffers
    kept = max_blocks - 1
    for l in range(num_layers):
        for b in range(batch_size):
            for h in range(num_kv_heads):
                src_blocks = [_decode_block_id(int(x)) for x in block_table[b]]
                expected_idx = []
                for m, bid in enumerate(src_blocks):
                    for s in range(block_size):
                        if flag[l, b, h, m, s]:
                            expected_idx.append((bid, s))
                assert len(expected_idx) == block_size * kept
                for pos, (bin_id, slot) in enumerate(expected_idx):
                    tb = int(target_table[b, pos // block_size])
                    tslot = pos % block_size
                    torch.testing.assert_close(
                        key_cache[l, tb, tslot, h], key_before[l, bin_id, slot, h]
                    )
                    torch.testing.assert_close(
                        value_cache[l, tb, tslot, h], val_before[l, bin_id, slot, h]
                    )
                    torch.testing.assert_close(
                        score_cache[l, tb, tslot, h], score_before[l, bin_id, slot, h]
                    )


def test_attention_score_gqa_padded_head_dim_and_last_block_mask():
    torch.manual_seed(4)
    num_layers, num_blocks, block_size = 1, 6, 64
    num_kv_heads, num_q_heads, head_dim = 2, 4, 96
    score_window_tokens, max_blocks, max_concurrency = 8, 3, 2
    k_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    query_cache = torch.randn(
        num_layers, max_concurrency, score_window_tokens, num_q_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    block_table = torch.tensor([[0, 1, -4]], device="cuda", dtype=torch.int32)
    seq_idx = torch.tensor([1], device="cuda", dtype=torch.int32)

    scores, logits = attention_score(
        k_cache, query_cache, seq_idx, block_table,
        softmax_scale=head_dim ** -0.5, reduced="mean", return_logits=True,
    )
    fused_scores = attention_score(
        k_cache, query_cache, seq_idx, block_table,
        softmax_scale=head_dim ** -0.5, reduced="mean", return_logits=False,
    )
    torch.testing.assert_close(fused_scores.float(), scores.float(), atol=2e-2, rtol=2e-2)
    # torch reference
    keys = []
    for raw in block_table[0].tolist():
        bid = _decode_block_id(int(raw))
        keys.append(k_cache[0, bid])  # [BS, Hkv, D]
    keys = torch.cat(keys, dim=0)  # [total, Hkv, D]
    q = query_cache[0, 1]  # [qlen, Hq, D]
    keys_rep = keys.repeat_interleave(num_q_heads // num_kv_heads, dim=1)
    raw_logits = torch.einsum("qhd,khd->hqk", q, keys_rep) * (head_dim ** -0.5)
    total = keys.shape[0]
    for r in range(score_window_tokens):
        last_allowed = total - score_window_tokens + r
        raw_logits[:, r, last_allowed + 1 :] = float("-inf")
    probs = torch.softmax(raw_logits, dim=-1)
    probs = probs.view(num_kv_heads, num_q_heads // num_kv_heads, score_window_tokens, total)
    probs = probs.max(dim=1).values.mean(dim=1)
    ref_scores = probs.view(num_layers, 1, num_kv_heads, max_blocks, block_size)
    torch.testing.assert_close(scores, ref_scores, atol=2e-2, rtol=2e-2)
    assert torch.isfinite(scores).all()


def test_compress_kv_in_place_safe():
    torch.manual_seed(5)
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 1, 3, 64, 1, 128
    key_cache = torch.randn(
        num_layers, num_blocks, block_size, num_kv_heads, head_dim,
        device="cuda", dtype=torch.float32,
    )
    value_cache = torch.randn_like(key_cache)
    # last source block encoded negative: actual block 2 -> -4
    block_table = torch.tensor([[0, 1, -4]], device="cuda", dtype=torch.int32)
    # compressed seq reuses the same table in place
    target_table = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32)
    rand_scores = torch.randn(num_layers, 1, num_kv_heads, 3, block_size, device="cuda")
    flag = topk_mask(rand_scores.view(num_layers, 1, num_kv_heads, -1), block_size * 2)
    flag = flag.view(num_layers, 1, num_kv_heads, 3, block_size)
    key_before = key_cache.clone()
    val_before = value_cache.clone()
    compress_kv(key_cache, value_cache, flag, block_table, target_table)
    expected_k = []
    expected_v = []
    for m, raw in enumerate(block_table[0].tolist()):
        bid = _decode_block_id(int(raw))
        for slot in range(block_size):
            if flag[0, 0, 0, m, slot]:
                expected_k.append(key_before[0, bid, slot, 0])
                expected_v.append(val_before[0, bid, slot, 0])
    out_k = torch.cat(
        [key_cache[0, b, :, 0] for b in target_table[0].tolist()[:2]], dim=0
    )
    out_v = torch.cat(
        [value_cache[0, b, :, 0] for b in target_table[0].tolist()[:2]], dim=0
    )
    torch.testing.assert_close(out_k, torch.stack(expected_k))
    torch.testing.assert_close(out_v, torch.stack(expected_v))


def test_window_mask_last_block_only():
    torch.manual_seed(6)
    L, B, H, M, BS, qlen = 1, 2, 2, 3, 64, 8
    scores = torch.zeros(L, B, H, M, BS, device="cuda", dtype=torch.float32)
    block_table = torch.tensor(
        [[0, 1, -4], [2, 3, -1]], device="cuda", dtype=torch.int32
    )
    from zipage.kernel.window_mask import window_mask

    out = window_mask(scores.clone(), block_table, qlen)
    # seq 0 last block (index 2) is encoded negative -> mask last qlen slots
    assert torch.isinf(out[:, 0, :, 2, BS - qlen :]).all()
    assert (out[:, 0, :, 2, : BS - qlen] == 0).all()
    assert (out[:, 0, :, :2, :] == 0).all()
    # seq 1 has no negative last block; nothing modified
    assert (out[:, 1] == 0).all()


def test_global_score_max_update_and_cache():
    torch.manual_seed(7)
    L, B, H, M, BS, NB = 1, 2, 2, 3, 64, 12
    scores = torch.randn(L, B, H, M, BS, device="cuda", dtype=torch.float32)
    score_cache = torch.randn(
        L, NB, BS, H, device="cuda", dtype=torch.float32
    )
    # seq0 last block negative (actual block 2 -> -4), seq1 has padding -1
    block_table = torch.tensor(
        [[0, 1, -4], [5, -1, -1]], device="cuda", dtype=torch.int32
    )
    compressed = torch.tensor([True, False], device="cuda", dtype=torch.bool)
    scores_before = scores.clone()
    cache_before = score_cache.clone()
    from zipage.kernel.global_score import global_score

    out = global_score(
        scores, score_cache, block_table, compressed,
        decay_factor=0.8, activate_method="max",
    )
    for b in range(B):
        for m in range(M):
            raw = int(block_table[b, m].item())
            if raw == -1:
                continue
            bid = _decode_block_id(raw)
            expected = scores_before[0, b, :, m, :]
            if bool(compressed[b].item()) and raw >= 0:
                expected = torch.maximum(
                    expected, cache_before[0, bid, :, :].T * 0.8
                )
            torch.testing.assert_close(out[0, b, :, m, :], expected)
            torch.testing.assert_close(
                score_cache[0, bid, :, :].T, expected
            )


def test_global_score_default_sum_update_and_cache():
    torch.manual_seed(8)
    layers, batch, heads, blocks, block_size, num_blocks = 1, 1, 2, 2, 32, 4
    scores = torch.randn(
        layers, batch, heads, blocks, block_size,
        device="cuda", dtype=torch.float32,
    )
    score_cache = torch.randn(
        layers, num_blocks, block_size, heads,
        device="cuda", dtype=torch.float32,
    )
    block_table = torch.tensor([[0, 2]], device="cuda", dtype=torch.int32)
    compressed = torch.tensor([True], device="cuda", dtype=torch.bool)
    scores_before = scores.clone()
    cache_before = score_cache.clone()
    from zipage.kernel.global_score import global_score

    out = global_score(scores, score_cache, block_table, compressed)
    for b in range(batch):
        for m in range(blocks):
            bid = int(block_table[b, m])
            expected = scores_before[0, b, :, m, :] + 0.5 * cache_before[
                0, bid
            ].T
            torch.testing.assert_close(out[0, b, :, m, :], expected)
            torch.testing.assert_close(
                score_cache[0, bid, :, :].T, expected
            )


def test_global_score_optional_per_kv_decay():
    torch.manual_seed(9)
    layers, batch, heads, blocks, block_size, num_blocks = 1, 1, 2, 2, 16, 4
    scores = torch.randn(
        layers, batch, heads, blocks, block_size,
        device="cuda", dtype=torch.float32,
    )
    score_cache = torch.randn(
        layers, num_blocks, block_size, heads,
        device="cuda", dtype=torch.float32,
    )
    block_table = torch.tensor([[0, 2]], device="cuda", dtype=torch.int32)
    compressed = torch.tensor([True], device="cuda", dtype=torch.bool)
    decay = torch.tensor([[0.2, 0.7]], device="cuda", dtype=torch.float32)
    scores_before = scores.clone()
    cache_before = score_cache.clone()
    from zipage.kernel.global_score import global_score

    out = global_score(
        scores, score_cache, block_table, compressed, decay=decay
    )
    for b in range(batch):
        for m in range(blocks):
            bid = int(block_table[b, m])
            expected = scores_before[0, b, :, m, :] + cache_before[
                0, bid
            ].T * decay[0, :, None]
            torch.testing.assert_close(out[0, b, :, m, :], expected)


def test_prepare_prefill_slot_and_score_row_mapping():
    from zipage.engine.model_runner import ModelRunner
    from zipage.engine.sequence import Sequence
    from zipage.utils.context import get_context, reset_context

    runner = object.__new__(ModelRunner)
    runner.block_size = 64
    runner.is_hybrid = False
    runner.score_window_tokens = 8

    # Single-block chunk ending at block boundary marks the tail query rows.
    seq = Sequence(list(range(64)))
    seq.block_table = [2]
    seq.prefill_pos = 0
    seq.kv_len = 0
    seq.prefill_chunk_len = 64
    runner.prepare_prefill([seq])
    ctx = get_context()
    assert ctx.slot_mapping.tolist() == list(range(2 * 64, 2 * 64 + 64))
    assert ctx.score_row_q.tolist() == list(range(56, 64))
    assert ctx.score_row_batch.tolist() == [0] * 8
    assert ctx.score_row_slots.tolist() == list(range(56, 64))
    assert ctx.score_block_tables.tolist() == [[2]]
    assert ctx.block_tables is None
    assert seq.prefill_pos == 64 and seq.kv_len == 64
    reset_context()

    # Multi-block chunk with non-contiguous physical blocks and kv_start > 0;
    # the chunk ends before the last block's tail window.
    seq2 = Sequence(list(range(150)))
    seq2.block_table = [4, 6, 8]
    seq2.prefill_pos = 100
    seq2.kv_len = 40
    seq2.prefill_chunk_len = 30
    runner.prepare_prefill([seq2])
    ctx = get_context()
    expected_slots = list(range(4 * 64 + 40, 4 * 64 + 64)) + list(
        range(6 * 64, 6 * 64 + 6)
    )
    assert ctx.slot_mapping.tolist() == expected_slots
    assert ctx.max_seqlen_q == 30 and ctx.max_seqlen_k == 70
    assert ctx.block_tables.tolist() == [[4, 6, 8]]
    assert ctx.score_row_q is None
    assert seq2.prefill_pos == 130 and seq2.kv_len == 70
    reset_context()


def test_prepare_prefill_mixed_decode_worker_uses_last_token():
    from zipage.engine.model_runner import ModelRunner
    from zipage.engine.sequence import Sequence
    from zipage.utils.context import get_context, reset_context

    runner = object.__new__(ModelRunner)
    runner.block_size = 64
    runner.is_hybrid = False
    runner.score_window_tokens = 8

    seq = Sequence(list(range(10)))
    # This is what a prefilled TP worker receives after unpickling.
    seq.token_ids = []
    seq.prefilled = True
    seq.last_token = 9
    seq.block_table = [2]
    seq.score_block_table = [4]
    seq.prefill_pos = 9
    seq.kv_len = 9
    seq.prefill_chunk_len = 1
    seq._mixed_decode = True
    input_ids, positions = runner.prepare_prefill([seq])
    assert input_ids.tolist() == [9]
    assert positions.tolist() == [9]
    ctx = get_context()
    assert ctx.slot_mapping.tolist() == [2 * 64 + 9]
    assert seq._mixed_decode is False
    assert seq.prefill_pos == 10 and seq.kv_len == 10
    reset_context()


def test_prepare_prefill_worker_consumes_only_serialized_chunk_tokens():
    from zipage.engine.model_runner import ModelRunner
    from zipage.engine.sequence import Sequence
    from zipage.utils.context import reset_context

    runner = object.__new__(ModelRunner)
    runner.block_size = 64
    runner.is_hybrid = False
    runner.score_window_tokens = 8

    seq = Sequence(list(range(20)))
    # Worker-side copy after chunk-only serialization.
    seq.token_ids = []
    seq.input_tokens = [10, 11, 12, 13]
    seq.block_table = [2]
    seq.score_block_table = [3]
    seq.prefill_pos = 4
    seq.prefill_chunk_len = 4
    seq.kv_len = 4
    input_ids, positions = runner.prepare_prefill([seq])
    assert input_ids.tolist() == [10, 11, 12, 13]
    assert positions.tolist() == [4, 5, 6, 7]
    assert seq.prefill_pos == 8 and seq.kv_len == 8
    reset_context()


@pytest.mark.skipif(not cuda_available, reason="CUDA required")
def test_prepare_score_block_tables_falls_back_before_padding():
    from zipage.engine.model_runner import ModelRunner
    from zipage.engine.sequence import Sequence

    runner = object.__new__(ModelRunner)
    a = Sequence([1, 2])
    a.block_table = [1, 2]
    a.score_block_table = []
    b = Sequence([3, 4])
    b.block_table = [5]
    b.score_block_table = [9]
    tables = runner.prepare_score_block_tables([a, b])
    assert tables.tolist() == [[1, 2], [9, -1]]


@pytest.mark.skipif(not cuda_available, reason="CUDA required")
@pytest.mark.parametrize("window", [16, 24, 48, 96, 128, 256])
def test_window_mask_supports_non_power_of_two_window(window):
    from zipage.kernel.window_mask import window_mask

    block_size = 256
    scores = torch.ones(
        1, 1, 1, 1, block_size, device="cuda", dtype=torch.float32
    )
    block_table = torch.tensor([[-2]], device="cuda", dtype=torch.int32)
    out = window_mask(scores, block_table, window)
    assert torch.isinf(out[..., -window:]).all()
    assert torch.isfinite(out[..., :-window]).all()


def test_prepare_sample_uses_valid_tokens_for_repetition_padding():
    from types import SimpleNamespace
    from zipage.engine.model_runner import ModelRunner
    from zipage.engine.sequence import Sequence

    runner = object.__new__(ModelRunner)
    runner.sampler = SimpleNamespace(repetition_penalty_processor=object())
    runner.config = SimpleNamespace(pad=None)
    empty = Sequence([1, 2, 3])
    history = Sequence([1, 2])
    for token in (10, 11, 12):
        history.append_token(token)
    token_ids, _, lengths = runner.prepare_sample([empty, history])
    assert lengths.tolist() == [0, 3]
    assert token_ids.shape == (2, 3)
    assert token_ids[0].tolist() == [0, 0, 0]
    assert token_ids[1].tolist() == [10, 11, 12]


def test_sampler_repetition_penalty_skips_empty_history_rows():
    from zipage.layers.sampler import Sampler

    sampler = Sampler()
    calls = []

    class Recorder:
        def __call__(self, tokens, logits):
            calls.append(tokens.clone())
            return logits

    sampler.repetition_penalty_processor = Recorder()
    logits = torch.zeros(2, 8, device="cuda")
    temperatures = torch.ones(2, device="cuda")
    past = torch.tensor([[0, 0, 0], [5, 6, 7]], device="cuda")
    lengths = torch.tensor([0, 3], device="cuda")
    out = sampler(
        logits,
        temperatures,
        past,
        greedy=True,
        past_token_lengths=lengths,
    )
    assert out.tolist() == [0, 0]
    assert len(calls) == 1
    assert calls[0].tolist() == [[5, 6, 7]]


@pytest.mark.skipif(not cuda_available, reason="CUDA required")
def test_fla_fused_gate_recurrent_matches_reference():
    import torch.nn.functional as F
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    torch.manual_seed(8)
    B, T, H, K, V = 1, 1, 4, 32, 32
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    dt_bias = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    h0 = torch.zeros(B, H, K, V, device="cuda", dtype=torch.float32)

    out, state = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, g=a, beta=b,
        initial_state=h0, output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log, dt_bias=dt_bias,
        use_beta_sigmoid_in_kernel=True,
    )
    assert torch.isfinite(out).all() and torch.isfinite(state).all()

    # Torch reference for one gated delta step.
    qf = F.normalize(q.float(), dim=-1)[:, 0] * (K ** -0.5)
    kf = F.normalize(k.float(), dim=-1)[:, 0]
    vf = v.float()[:, 0]
    beta = b.float().sigmoid()[:, 0]
    decay = (
        -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    ).exp()[:, 0]
    st = h0 * decay[..., None, None]
    kv_mem = (st * kf[..., None]).sum(dim=-2)
    delta = (vf - kv_mem) * beta[..., None]
    st = st + kf[..., None] * delta[..., None, :]
    ref_out = (st * qf[..., None]).sum(dim=-2)
    torch.testing.assert_close(out.float()[:, 0], ref_out, atol=0.08, rtol=0.05)
    torch.testing.assert_close(state, st, atol=0.05, rtol=0.05)


@pytest.mark.skipif(not cuda_available, reason="CUDA required")
def test_qwen35_packed_prefill_matches_per_sequence():
    from types import SimpleNamespace
    from zipage.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from zipage.utils.context import reset_context, set_context

    torch.manual_seed(9)
    cfg = SimpleNamespace(
        hidden_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    layer = Qwen3_5GatedDeltaNet(cfg, 0).cuda().to(torch.bfloat16)
    total = 12
    x = torch.randn(total, 64, device="cuda", dtype=torch.bfloat16)
    cu = [0, 5, total]
    seq_ids = [101, 102]

    layer.clear_request_states(seq_ids)
    ref = torch.cat(
        [
            layer._linear_attn_prefill_seq(x[:5], 101),
            layer._linear_attn_prefill_seq(x[5:], 102),
        ],
        dim=0,
    )
    ref_states = {
        rid: {k: v.clone() for k, v in layer._states[rid].items()}
        for rid in seq_ids
    }

    layer.clear_request_states(seq_ids)
    cu_t = torch.tensor(cu, device="cuda", dtype=torch.int32)
    set_context(
        True,
        cu_t,
        cu_t,
        7,
        total,
        torch.zeros(total, dtype=torch.int32, device="cuda"),
        seq_ids=seq_ids,
    )
    try:
        out = layer(torch.arange(total, device="cuda"), x)
    finally:
        reset_context()
    torch.testing.assert_close(out, ref)
    for rid in seq_ids:
        for key in ("conv", "recurrent"):
            torch.testing.assert_close(
                layer._states[rid][key], ref_states[rid][key]
            )


@pytest.mark.skipif(not cuda_available, reason="CUDA required")
def test_qwen35_batched_decode_matches_sequential_decode():
    from types import SimpleNamespace
    from zipage.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from zipage.utils.context import reset_context, set_context

    torch.manual_seed(10)
    cfg = SimpleNamespace(
        hidden_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    layer = Qwen3_5GatedDeltaNet(cfg, 0).cuda().to(torch.bfloat16)
    seq_ids = [201, 202]
    pre0 = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16)
    pre1 = torch.randn(7, 64, device="cuda", dtype=torch.bfloat16)
    dec = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)

    # Initialize states with per-sequence prefill.
    layer.clear_request_states(seq_ids)
    layer._linear_attn_prefill_seq(pre0, 201)
    layer._linear_attn_prefill_seq(pre1, 202)
    init_states = {
        rid: {k: v.clone() for k, v in layer._states[rid].items()}
        for rid in seq_ids
    }
    set_context(False, seq_ids=seq_ids)
    try:
        batched = layer(torch.zeros(2, device="cuda", dtype=torch.long), dec)
    finally:
        reset_context()
    batch_states = {
        rid: {k: v.clone() for k, v in layer._states[rid].items()}
        for rid in seq_ids
    }

    # Sequential reference with restored initial states.
    layer.clear_request_states(seq_ids)
    for rid in seq_ids:
        layer._states[rid] = {
            k: v.clone() for k, v in init_states[rid].items()
        }
    seq_out = torch.cat(
        [
            layer._linear_attn_decode(dec[0:1], [seq_ids[0]]),
            layer._linear_attn_decode(dec[1:2], [seq_ids[1]]),
        ],
        dim=0,
    )
    torch.testing.assert_close(batched, seq_out, atol=1e-2, rtol=1e-2)
    for rid in seq_ids:
        for key in ("conv", "recurrent"):
            torch.testing.assert_close(
                batch_states[rid][key],
                layer._states[rid][key],
                atol=2e-2,
                rtol=1e-2,
            )
