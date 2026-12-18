import threading
from types import SimpleNamespace

import pytest
import torch

from zipage.engine.request import RequestHandle
from zipage.engine.scheduler import Scheduler
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.engine.zipage_engine import LLMEngine
from zipage.kernel.conv_verify import causal_conv1d_verify
from zipage.kernel.gdn_verify import gdn_verify
from zipage.kernel.rms_norm import gated_rms_norm
from zipage.sampling_params import SamplingParams

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_gdn_verify_matches_reference_and_strides():
    torch.manual_seed(0)
    T, H, HV, K, V = 3, 2, 4, 8, 8
    pad = 7
    proj = torch.randn(T, pad + 2 * H * K + HV * V + 2 * HV, dtype=torch.float32, device=DEVICE)
    q = proj[:, pad : pad + H * K].reshape(T, H, K)
    k = proj[:, pad + H * K : pad + 2 * H * K].reshape(T, H, K)
    v = proj[:, pad + 2 * H * K : pad + 2 * H * K + HV * V].reshape(T, HV, V)
    g = proj[:, -2 * HV : -HV]
    beta = proj[:, -HV:]
    A_log = torch.randn(HV, device=DEVICE)
    dt_bias = torch.randn(HV, device=DEVICE)
    h0 = torch.randn(1, HV, K, V, device=DEVICE)
    hs = torch.empty(T, HV, K, V, device=DEVICE)
    out = torch.empty(1, T, HV, V, device=DEVICE)
    o = gdn_verify(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0),
        beta.unsqueeze(0), A_log, dt_bias, h0, hs, out=out,
    )
    # Reference recurrence
    h = h0[0].clone()
    ref_hs = []
    ref_o = []
    a = torch.exp(A_log.float())
    for t in range(T):
        qt = q[t].float()
        kt = k[t].float()
        vt = v[t].float()
        qt = qt / torch.sqrt((qt * qt).sum(-1, keepdim=True) + 1e-6)
        kt = kt / torch.sqrt((kt * kt).sum(-1, keepdim=True) + 1e-6)
        qt = qt * (K ** -0.5)
        rep = HV // H
        kt_r = kt.repeat_interleave(rep, 0)
        qt_r = qt.repeat_interleave(rep, 0)
        bt = torch.sigmoid(beta[t].float())
        gt = -a * torch.nn.functional.softplus(g[t].float() + dt_bias.float())
        h = h * torch.exp(gt)[:, None, None]
        resid = bt[:, None] * (vt - torch.einsum("hkv,hk->hv", h, kt_r))
        h = h + kt_r[:, :, None] * resid[:, None, :]
        ref_hs.append(h.clone())
        ref_o.append(torch.einsum("hkv,hk->hv", h, qt_r))
    torch.testing.assert_close(hs, torch.stack(ref_hs), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(o[0].float(), torch.stack(ref_o), atol=1e-4, rtol=1e-4)


def test_conv_verify_strided_and_snapshots():
    torch.manual_seed(1)
    T, C, K_state = 4, 6, 3
    x_pad = torch.randn(T, C + 5, device=DEVICE)
    x = x_pad[:, :C]
    state = torch.randn(C, K_state, device=DEVICE)
    weight = torch.randn(C, K_state + 1, device=DEVICE)
    states_out = torch.empty(T, C, K_state, device=DEVICE)
    out, states_out = causal_conv1d_verify(state, x, weight, states_out=states_out)
    cur = state.clone()
    for t in range(T):
        window = torch.cat([cur, x[t : t + 1].T], dim=1).unsqueeze(0)
        conv = torch.nn.functional.conv1d(
            window, weight.unsqueeze(1), groups=C
        ).squeeze(0).squeeze(-1)
        ref = torch.nn.functional.silu(conv)
        torch.testing.assert_close(out[t], ref, atol=1e-5, rtol=1e-5)
        cur = window[0, :, -K_state:]
        torch.testing.assert_close(states_out[t], cur, atol=1e-5, rtol=1e-5)


def test_gated_rms_norm_strided_3d_gate():
    torch.manual_seed(2)
    T, HV, D = 3, 4, 16
    x = torch.randn(T, HV, D, device=DEVICE)
    gate_pad = torch.randn(T, HV * D + 9, device=DEVICE)
    gate = gate_pad[:, : HV * D].reshape(T, HV, D)
    weight = torch.randn(D, device=DEVICE)
    y_strided = gated_rms_norm(x, gate, weight, 1e-6)
    y_contig = gated_rms_norm(x, gate.contiguous(), weight, 1e-6)
    torch.testing.assert_close(y_strided, y_contig, atol=1e-5, rtol=1e-5)


def test_sample_logits_greedy_and_distribution():
    cuda = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if cuda.type == "cpu" and not torch.cuda.is_available():
        # CPU fallback path
        from zipage.kernel.sampling import sample_logits
    from zipage.kernel.sampling import sample_logits

    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float32, device=cuda)
    temps = torch.tensor([0.0], device=cuda)
    assert sample_logits(logits, temps)[0].item() == 3
    temps = torch.tensor([1.0], device=cuda)
    counts = torch.zeros(4)
    for i in range(400):
        counts[sample_logits(logits, temps, seed=100 + i)[0].item()] += 1
    probs = torch.softmax(logits[0], dim=-1).cpu()
    freq = counts / counts.sum()
    assert (freq - probs).abs().max() < 0.08


def test_sampler_greedy_flag_returns_argmax():
    from zipage.layers.sampler import Sampler

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = Sampler()
    logits = torch.tensor(
        [[0.5, 3.0, 3.0, 1.0]], dtype=torch.float32, device=device
    )
    temperatures = torch.zeros(1, dtype=torch.float32, device=device)
    # Lowest index wins ties.
    assert sampler(
        logits, temperatures, None, greedy=True
    ).item() == 1


def _make_scheduler():
    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=64,
        eos=5,
        num_kvcache_blocks=32,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=3,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=4,
        max_concurrency=4,
        enable_hybrid_engine=False,
        query_cache_len=2,
    )
    return Scheduler(cfg)


def test_postprocess_spec_stops_at_stop_token():
    sch = _make_scheduler()
    seq = Sequence([1, 2, 3], SamplingParams(max_tokens=10))
    seq.session_id = "s"
    seq.status = SequenceStatus.RUNNING
    sch.running.append(seq)
    events = sch.postprocess_spec(seq, [7, 8, 5, 9])
    assert [tok for _, tok in events] == [7, 8, 5]
    assert seq.is_finished
    assert seq.finish_reason == "stop"


def test_postprocess_spec_stops_at_max_tokens():
    sch = _make_scheduler()
    seq = Sequence([1, 2, 3], SamplingParams(max_tokens=2))
    seq.session_id = "s"
    seq.status = SequenceStatus.RUNNING
    sch.running.append(seq)
    events = sch.postprocess_spec(seq, [7, 8, 9])
    assert [tok for _, tok in events] == [7, 8]
    assert seq.is_finished
    assert seq.finish_reason == "length"


def test_dispatch_events_marks_only_last_token_finished():
    engine = object.__new__(LLMEngine)
    engine._condition = threading.RLock()
    engine._request_handles = {}
    engine._seq_handles = {}
    engine._session_active = {}
    seq = Sequence([1, 2, 3])
    seq.status = SequenceStatus.FINISHED
    seq.finish_reason = "stop"
    handle = RequestHandle("req", seq, engine)
    engine._request_handles["req"] = handle
    engine._seq_handles[seq.request_id] = handle
    engine._dispatch_events([(seq, 7), (seq, 8), (seq, 9)])
    tokens = []
    while True:
        event = handle.get()
        tokens.extend(event.token_ids)
        if event.finished:
            break
    assert tokens == [7, 8, 9]
    assert handle.finished


def test_detokenizer_records_matched_stop_string():
    class Tok:
        def decode(self, ids, **kwargs):
            return "".join(chr(i) for i in ids)

    from zipage.engine.detokenizer import IncrementalDetokenizer

    det = IncrementalDetokenizer(
        Tok(), skip_special_tokens=False, stop_strings=["END"]
    )
    out = ""
    hit = False
    for ch in "helloENDworld":
        delta, hit = det.add_token(ord(ch))
        out += delta
        if hit:
            break
    assert hit
    assert det.matched_stop == "END"
    assert out == "hello"


def test_model_has_mtp_detects_qwen35_config(tmp_path):
    import json
    from zipage.cli import model_has_mtp

    assert model_has_mtp(str(tmp_path)) is False
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1}})
    )
    assert model_has_mtp(str(tmp_path)) is True
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 0}})
    )
    assert model_has_mtp(str(tmp_path)) is False


def test_scheduler_preempts_compressed_peer_to_make_progress():
    from zipage.engine.scheduler import Scheduler

    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=16,
        eos=5,
        num_kvcache_blocks=2,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=1,  # block_manager limit = max_blocks_per_seq = 2
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        max_concurrency=4,
        enable_hybrid_engine=False,
        query_cache_len=2,
        speculative_tokens=0,
    )
    sch = Scheduler(cfg)
    sch.block_manager._allocate_block(0)
    sch.block_manager._allocate_block(1)
    a = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=10))
    b = Sequence([6, 7, 8, 9, 10], SamplingParams(max_tokens=10))
    for seq, page in ((a, 0), (b, 1)):
        seq.status = SequenceStatus.RUNNING
        seq.block_table = [page]
        seq.kv_len = 4  # at a page boundary with no free blocks
    b.compressed = True
    sch.running.extend([a, b])
    ready, is_prefill = sch.schedule()
    assert not is_prefill
    assert ready == [a]
    assert b in sch.waiting
    assert b.compressed is False


def test_engine_prefers_serialized_spec_for_two_streams():
    from zipage.engine.zipage_engine import LLMEngine

    engine = object.__new__(LLMEngine)
    engine.speculative_enabled = True
    engine._spec_serial_rr = 0
    engine.time_record = {"spec_calls": 10, "spec_tokens": 40}
    seqs = [Sequence([1, 2]), Sequence([3, 4])]
    first = engine._maybe_limit_spec_batch(seqs, False)
    second = engine._maybe_limit_spec_batch(seqs, False)
    assert len(first) == len(second) == 1
    assert first[0] is not second[0]
    # Low acceptance batches normally; prefill is never limited.
    engine.time_record = {"spec_calls": 10, "spec_tokens": 18}
    assert len(engine._maybe_limit_spec_batch(seqs, False)) == 2
    engine.time_record = {"spec_calls": 10, "spec_tokens": 40}
    assert len(engine._maybe_limit_spec_batch(seqs, True)) == 2


def test_engine_batches_spec_decode_for_mtp():
    from types import SimpleNamespace
    from collections import defaultdict
    from zipage.engine.zipage_engine import LLMEngine

    engine = object.__new__(LLMEngine)
    engine.speculative_enabled = True
    engine.spec_batch_enabled = True
    engine.spec_max_batch = 2
    engine.speculative_tokens = 4
    engine._spec_serial_rr = 0
    engine.time_record = defaultdict(int)

    class FakeRunner:
        def __init__(self):
            self.sampler = SimpleNamespace(repetition_penalty_processor=None)
            self.calls = []
            self._last_spec_stats = {
                "draft": 8,
                "accepted": 6,
                "bonus": 1,
                "tokens": 7,
                "batch": 2,
            }

        def call(self, name, *args):
            self.calls.append((name, args))
            if name == "spec_decode_batch":
                return [[10, 11, 12], [20]]
            raise AssertionError(f"unexpected call {name}")

    class FakeScheduler:
        def postprocess_spec(self, seq, tokens):
            return [(seq, tok) for tok in tokens]

    engine.model_runner = FakeRunner()
    engine.scheduler = FakeScheduler()
    seqs = [Sequence([1, 2]), Sequence([3, 4])]
    # With batched verify supported, do not serialize the two streams.
    assert len(engine._maybe_limit_spec_batch(seqs, False)) == 2
    out = engine._spec_decode_seqs(seqs)
    assert out is not None
    events, count = out
    assert count == 4 and len(events) == 4
    assert engine.model_runner.calls[0][0] == "spec_decode_batch"
    assert engine.time_record["spec_calls"] == 1
    assert engine.time_record["spec_tokens"] == 4
    assert engine.time_record["spec_draft"] == 8
    assert engine.time_record["spec_bonus"] == 1
    # Sequences requiring compression skip speculation.
    seqs[0].require_compress = True
    assert engine._spec_decode_seqs(seqs) is None
