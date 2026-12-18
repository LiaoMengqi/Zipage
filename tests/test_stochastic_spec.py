from types import SimpleNamespace

import pytest
import torch

from zipage.kernel.sampling import _sample_partial_kernel_seedptr, _sample_reduce_kernel
from zipage.kernel.spec_sample import spec_verify_sample

cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="CUDA required")


def _make_ws(V, B, max_T, max_batch):
    nblk = (V + 4095) // 4096
    dev = "cuda"
    rows_t = B * max_T
    rows_d = max_T * max_batch
    return {
        "p_lse": torch.empty(rows_t, dtype=torch.float32, device=dev),
        "q_lse": torch.empty(rows_d, dtype=torch.float32, device=dev),
        "p_part_max": torch.empty((rows_t, nblk), dtype=torch.float32, device=dev),
        "p_part_sum": torch.empty((rows_t, nblk), dtype=torch.float32, device=dev),
        "q_part_max": torch.empty((rows_d, nblk), dtype=torch.float32, device=dev),
        "q_part_sum": torch.empty((rows_d, nblk), dtype=torch.float32, device=dev),
        "draft_temps_full": torch.ones(rows_d, dtype=torch.float32, device=dev),
        "ratio": torch.empty(rows_t, dtype=torch.float32, device=dev),
        "resid": torch.empty(rows_t, dtype=torch.int64, device=dev),
        "r_part_val": torch.empty((rows_t, nblk), dtype=torch.float32, device=dev),
        "r_part_idx": torch.empty((rows_t, nblk), dtype=torch.int64, device=dev),
    }


def test_spec_verify_sample_ratio_and_residual_distribution():
    torch.manual_seed(0)
    V = 64
    B, k, T, max_T, max_batch = 1, 1, 2, 2, 2
    p = torch.full((V,), 1e-6, dtype=torch.float32)
    q = torch.full((V,), 1e-6, dtype=torch.float32)
    p[:3] = torch.tensor([0.6, 0.35, 0.05])
    q[:3] = torch.tensor([0.3, 0.1, 0.6])
    p = p / p.sum()
    q = q / q.sum()
    target_logits = torch.zeros((B * T, V), dtype=torch.bfloat16, device="cuda")
    target_logits[0] = torch.log(p.to("cuda")).to(torch.bfloat16)
    draft_logits = torch.zeros(
        (max_T * max_batch, V), dtype=torch.bfloat16, device="cuda"
    )
    draft_logits[0] = torch.log(q.to("cuda")).to(torch.bfloat16)
    target_temps = torch.ones(B * T, dtype=torch.float32, device="cuda")
    draft_temps = torch.ones(max_batch, dtype=torch.float32, device="cuda")
    draft_tokens = torch.zeros((max_batch, max_T), dtype=torch.int64, device="cuda")
    draft_tokens[0, 0] = 2  # a token where q > p
    ws = _make_ws(V, B, max_T, max_batch)
    ratio, resid = spec_verify_sample(
        target_logits,
        target_temps,
        draft_logits,
        draft_temps,
        draft_tokens,
        B,
        k,
        T,
        max_batch,
        ws,
        seed=1,
    )
    expected = torch.log(p[2]) - torch.log(q[2])
    torch.testing.assert_close(
        ratio[0].float(), expected.to("cuda"), atol=2e-2, rtol=2e-2
    )
    # Residual distribution is (p-q)+ normalized over {0,1}: both ~0.5; token 2
    # (where q > p) must never be sampled.
    counts = torch.zeros(4, dtype=torch.int64)
    n = 120
    for s in range(n):
        _, r = spec_verify_sample(
            target_logits,
            target_temps,
            draft_logits,
            draft_temps,
            draft_tokens,
            B,
            k,
            T,
            max_batch,
            ws,
            seed=100 + s,
        )
        counts[int(r[0].item())] += 1
    assert counts[2].item() == 0
    assert counts[3].item() == 0
    assert 35 <= counts[0].item() <= 85
    assert 35 <= counts[1].item() <= 85


def test_spec_verify_sample_is_stable_at_very_low_temperature():
    import math

    V = 2
    B, k, T, max_T, max_batch = 1, 1, 2, 2, 2
    target_logits = torch.full(
        (B * T, V), 32.0, dtype=torch.float32, device="cuda"
    )
    draft_logits = torch.zeros(
        (max_T * max_batch, V), dtype=torch.float32, device="cuda"
    )
    draft_logits[0] = torch.tensor(
        [32.0, 0.0], dtype=torch.float32, device="cuda"
    )
    target_temps = torch.full(
        (B * T,), 1e-6, dtype=torch.float32, device="cuda"
    )
    draft_temps = torch.full(
        (max_batch,), 1e-6, dtype=torch.float32, device="cuda"
    )
    draft_tokens = torch.zeros(
        (max_batch, max_T), dtype=torch.int64, device="cuda"
    )
    ws = _make_ws(V, B, max_T, max_batch)
    ratio, _ = spec_verify_sample(
        target_logits,
        target_temps,
        draft_logits,
        draft_temps,
        draft_tokens,
        B,
        k,
        T,
        max_batch,
        ws,
        seed=3,
    )
    # Target has p(0)=0.5 while Draft has q(0)=1.0.  The log ratio must
    # remain log(0.5) instead of collapsing to 0 from FP32 lse cancellation.
    expected = torch.tensor(
        [math.log(0.5)], dtype=torch.float32, device="cuda"
    )
    torch.testing.assert_close(
        ratio[0].float(), expected[0], atol=5e-3, rtol=1e-3
    )


def test_spec_verify_sample_with_candidate_mapping():
    torch.manual_seed(2)
    V, W = 64, 6
    cand_ids = [0, 3, 10, 20, 40, 60]
    B, k, T, max_T, max_batch = 1, 1, 2, 2, 2
    p = torch.full((V,), 1e-6, dtype=torch.float32)
    q = torch.full((W,), 1e-6, dtype=torch.float32)
    p[3], p[10], p[20], p[33] = 0.45, 0.25, 0.20, 0.10
    p = p / p.sum()
    q[1], q[2], q[3] = 0.55, 0.15, 0.20  # ids 3, 10, 20
    q = q / q.sum()
    target_logits = torch.zeros((B * T, V), dtype=torch.bfloat16, device="cuda")
    target_logits[0] = torch.log(p.to("cuda")).to(torch.bfloat16)
    draft_logits = torch.zeros(
        (max_T * max_batch, W), dtype=torch.bfloat16, device="cuda"
    )
    draft_logits[0] = torch.log(q.to("cuda")).to(torch.bfloat16)
    target_temps = torch.ones(B * T, dtype=torch.float32, device="cuda")
    draft_temps = torch.ones(max_batch, dtype=torch.float32, device="cuda")
    draft_tokens = torch.zeros((max_batch, max_T), dtype=torch.int64, device="cuda")
    draft_tokens[0, 0] = 10
    draft_local = torch.zeros((max_batch, max_T), dtype=torch.int64, device="cuda")
    draft_local[0, 0] = 2
    id_map = torch.tensor(cand_ids, dtype=torch.int64, device="cuda")
    inv_map = torch.full((V,), -1, dtype=torch.int32, device="cuda")
    inv_map[id_map] = torch.arange(W, dtype=torch.int32, device="cuda")
    ws = _make_ws(V, B, max_T, max_batch)
    ratio, _ = spec_verify_sample(
        target_logits,
        target_temps,
        draft_logits,
        draft_temps,
        draft_tokens,
        B,
        k,
        T,
        max_batch,
        ws,
        seed=1,
        draft_local_tokens=draft_local,
        inv_map=inv_map,
    )
    expected = torch.log(p[10]) - torch.log(q[2])
    torch.testing.assert_close(
        ratio[0].float(), expected.to("cuda"), atol=3e-2, rtol=3e-2
    )
    # Residual (p - q)+ has mass on candidate id 10 and non-candidate id 33.
    counts = torch.zeros(V, dtype=torch.int64)
    n = 100
    for s in range(n):
        _, r = spec_verify_sample(
            target_logits,
            target_temps,
            draft_logits,
            draft_temps,
            draft_tokens,
            B,
            k,
            T,
            max_batch,
            ws,
            seed=200 + s,
            draft_local_tokens=draft_local,
            inv_map=inv_map,
        )
        counts[int(r[0].item())] += 1
    assert counts[10].item() + counts[33].item() == n
    assert 25 <= counts[10].item() <= 75
    assert 25 <= counts[33].item() <= 75


def test_seedptr_sampler_greedy_matches_argmax():
    torch.manual_seed(1)
    V = 128
    logits = torch.randn(2, V, dtype=torch.bfloat16, device="cuda")
    temps = torch.zeros(2, dtype=torch.float32, device="cuda")
    seed = torch.tensor([12345], dtype=torch.int32, device="cuda")
    num_blocks = (V + 4095) // 4096
    part_val = torch.empty((2, num_blocks), dtype=torch.float32, device="cuda")
    part_idx = torch.empty((2, num_blocks), dtype=torch.int64, device="cuda")
    out = torch.empty(2, dtype=torch.int64, device="cuda")
    _sample_partial_kernel_seedptr[(2, num_blocks)](
        logits,
        temps,
        seed,
        part_val,
        part_idx,
        V,
        STEP=0,
        MAX_BATCH=2,
        BLOCK=4096,
        num_warps=8,
    )
    _sample_reduce_kernel[(2,)](
        part_val,
        part_idx,
        out,
        NUM_BLOCKS=num_blocks,
        BLOCK_N=1,
        num_warps=4,
    )
    assert out.tolist() == torch.argmax(logits, dim=-1).tolist()


def test_seedptr_sampler_uses_distinct_noise_per_draft_step():
    V, B, T = 256, 4, 8
    logits = torch.zeros(B, V, dtype=torch.float32, device="cuda")
    temps = torch.ones(B, dtype=torch.float32, device="cuda")
    seed = torch.tensor([12345], dtype=torch.int32, device="cuda")
    num_blocks = (V + 4095) // 4096
    outputs = []
    for step in range(T):
        part_val = torch.empty(
            (B, num_blocks), dtype=torch.float32, device="cuda"
        )
        part_idx = torch.empty(
            (B, num_blocks), dtype=torch.int64, device="cuda"
        )
        out = torch.empty(B, dtype=torch.int64, device="cuda")
        _sample_partial_kernel_seedptr[(B, num_blocks)](
            logits,
            temps,
            seed,
            part_val,
            part_idx,
            V,
            STEP=step,
            MAX_BATCH=B,
            BLOCK=4096,
            num_warps=8,
        )
        _sample_reduce_kernel[(B,)](
            part_val,
            part_idx,
            out,
            NUM_BLOCKS=num_blocks,
            BLOCK_N=1,
            num_warps=4,
        )
        outputs.append(out.clone())
    tokens = torch.stack(outputs)
    assert bool((tokens != tokens[0]).any())


def test_sample_logits_reaches_tail_beyond_old_gumbel_upper_clip():
    from zipage.kernel.sampling import sample_logits

    rows, vocab = 8192, 8192
    logits = torch.zeros(
        (rows, vocab), dtype=torch.float32, device="cuda"
    )
    logits[:, 1:] = -16.05
    temperatures = torch.ones(rows, dtype=torch.float32, device="cuda")
    out = sample_logits(logits, temperatures, seed=777)
    assert int((out != 0).sum().item()) > 0


def test_choose_spec_k_adapts_and_updates_survival():
    from zipage.engine.model_runner import ModelRunner

    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(speculative_tokens=6)
    runner.mtp_runner = object()
    runner._spec_surv = None
    runner._spec_last_k = 0
    runner._spec_steps = 0
    assert 3 <= runner._choose_spec_k(6) <= 4
    for _ in range(4):
        runner._update_spec_acceptance(6, [0])
    assert runner._choose_spec_k(6) <= 2
    for _ in range(8):
        runner._update_spec_acceptance(6, [6])
    assert runner._choose_spec_k(6) >= 4


def test_spec_acceptance_skips_draft_positions_after_eos_stop():
    from zipage.engine.model_runner import ModelRunner

    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(speculative_tokens=4)
    runner.mtp_runner = object()
    runner._spec_surv = None
    runner._spec_last_k = 0
    runner._spec_steps = 0
    # Accepted=4 drafts, but EOS at the first kept token: only position 1 was
    # actually observed; positions 2..4 must not be counted as failures.
    runner._update_spec_acceptance(4, [1], [1])
    assert runner._spec_succ[1] == 1.0
    assert runner._spec_fail[1] == 0.0
    assert runner._spec_fail[2] == 0.0
    assert runner._spec_fail[3] == 0.0
    assert runner._spec_fail[4] == 0.0


def test_spec_acceptance_still_counts_normal_rejection():
    from zipage.engine.model_runner import ModelRunner

    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(speculative_tokens=4)
    runner.mtp_runner = object()
    runner._spec_surv = None
    runner._spec_last_k = 0
    runner._spec_steps = 0
    # One accepted draft followed by a real rejection at position 2; no stop.
    runner._update_spec_acceptance(4, [1], [2])
    assert runner._spec_succ[1] == 1.0
    assert runner._spec_fail[2] == 1.0
    assert runner._spec_fail[3] == 0.0


def test_choose_spec_k_falls_back_to_normal_decode_under_zero_acceptance():
    from zipage.engine.model_runner import ModelRunner

    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(speculative_tokens=4)
    runner.mtp_runner = SimpleNamespace(draft_cost_ratio=0.16)
    runner._spec_surv = None
    runner._spec_last_k = 0
    runner._spec_steps = 0
    choices = []
    for _ in range(160):
        runner._update_spec_acceptance(4, [0], [4])
        choices.append(runner._choose_spec_k(4))
    assert choices.count(0) > 0
    # Periodic exploration still retries speculation instead of disabling it
    # permanently, while normal decisions use k=0.
    assert any(choice > 0 for choice in choices[-8:])
    assert 0 in choices[-8:]


def test_spec_decode_returns_none_when_adaptive_k_is_zero():
    from zipage.engine.model_runner import ModelRunner

    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(speculative_tokens=4)
    runner._verify_graphs = {"g": object()}
    runner._verify_vars = {
        "block_tables": torch.zeros(1, 1, dtype=torch.int32)
    }
    runner.spec_max_batch = 1
    runner.block_size = 4
    runner.max_pages_for = lambda seq: 4
    runner._last_spec_stats = None
    runner._choose_spec_k = lambda max_allowed: 0
    seq = SimpleNamespace(
        block_table=[0],
        kv_len=0,
    )
    assert runner._spec_decode_batch_impl([seq], max_k=4) is None


def test_stochastic_spec_single_step_matches_target_distribution():
    import math
    import random

    torch.manual_seed(3)
    V = 64
    B, k, T, max_T, max_batch = 1, 1, 2, 2, 2
    p = torch.zeros(V, dtype=torch.float32)
    q = torch.zeros(V, dtype=torch.float32)
    p[:3] = torch.tensor([0.55, 0.30, 0.15])
    q[:3] = torch.tensor([0.25, 0.25, 0.50])
    target_logits = torch.zeros((B * T, V), dtype=torch.bfloat16, device="cuda")
    target_logits[0] = torch.log(p.to("cuda")).to(torch.bfloat16)
    draft_logits = torch.zeros(
        (max_T * max_batch, V), dtype=torch.bfloat16, device="cuda"
    )
    draft_logits[0] = torch.log(q.to("cuda")).to(torch.bfloat16)
    target_temps = torch.ones(B * T, dtype=torch.float32, device="cuda")
    draft_temps = torch.ones(max_batch, dtype=torch.float32, device="cuda")
    draft_tokens = torch.zeros((max_batch, max_T), dtype=torch.int64, device="cuda")
    ws = _make_ws(V, B, max_T, max_batch)
    rng = random.Random(7)
    counts = torch.zeros(3, dtype=torch.float32)
    n = 200
    q_cpu = q[:3].double()
    for s in range(n):
        x = int(torch.multinomial(q_cpu, 1).item())
        draft_tokens[0, 0] = x
        ratio, resid = spec_verify_sample(
            target_logits,
            target_temps,
            draft_logits,
            draft_temps,
            draft_tokens,
            B,
            k,
            T,
            max_batch,
            ws,
            seed=1000 + s,
        )
        lr = float(ratio[0].item())
        u = rng.random()
        if math.log(u) < min(0.0, lr):
            out = x
        else:
            out = int(resid[0].item())
        counts[out] += 1
    emp = counts / n
    assert (emp[:3] - p[:3]).abs().max().item() < 0.13
