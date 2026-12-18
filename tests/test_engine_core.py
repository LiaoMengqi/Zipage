import math
import queue
from types import SimpleNamespace

import pytest

from zipage.engine.block_manager import BlockManager
from zipage.engine.detokenizer import IncrementalDetokenizer
from zipage.engine.request import RequestHandle, StreamEvent
from zipage.engine.scheduler import Scheduler
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.sampling_params import SamplingParams


def make_config(
    block_size=4,
    num_blocks=200,
    max_cache_blocks=3,
    budget=8,
    ratio=0.0,
    min_pages=0,
    max_seqs=8,
):
    return SimpleNamespace(
        max_num_seqs=max_seqs,
        max_num_batched_tokens=budget,
        eos=-999,
        num_kvcache_blocks=num_blocks,
        kvcache_block_size=block_size,
        max_cache_blocks_per_seq=max_cache_blocks,
        enable_prefix_cache=False,
        dynamic_cache_ratio=ratio,
        min_cache_pages=min_pages or (max_cache_blocks + 1),
        max_concurrency=16,
        score_window_tokens=2,
    )


def check_bm_invariants(sch: Scheduler, total_blocks: int):
    bm = sch.block_manager
    assert len(bm.used_block_ids) + len(bm.free_block_ids) == total_blocks
    assert set(bm.used_block_ids).isdisjoint(bm.free_block_ids)
    for block in bm.blocks:
        if block.block_id in bm.free_block_ids:
            assert block.ref_count == 0
        else:
            assert block.ref_count >= 1


def simulate_prefill_decode(
    sch: Scheduler,
    seqs: list[Sequence],
    total_blocks: int = 200,
    max_steps: int = 20000,
):
    """Simulate model runner prefill/decode updates and scheduler postprocess."""
    compression_events = 0
    steps = 0
    while not sch.is_finished():
        steps += 1
        assert steps < max_steps
        batch, is_prefill = sch.schedule()
        assert batch, "scheduler made no progress"
        if is_prefill:
            compress_seqs = [s for s in batch if s.require_compress]
            if compress_seqs:
                for seq in compress_seqs:
                    limit = sch.block_manager.max_pages_for(seq)
                    assert seq.compress_pages == limit
                    assert len(seq.new_block_table) == limit
                sch.postprocess(compress_seqs)
                compression_events += len(compress_seqs)
            token_ids = []
            for seq in batch:
                limit = sch.block_manager.max_pages_for(seq)
                chunk = seq.prefill_chunk_len
                assert chunk > 0
                kv_start = seq.kv_len
                kv_end = kv_start + chunk
                assert kv_end <= limit * sch.block_size
                needed_blocks = math.ceil(kv_end / sch.block_size)
                assert len(seq.block_table) >= needed_blocks
                for i in range(chunk):
                    block_idx = (kv_start + i) // sch.block_size
                    assert block_idx < len(seq.block_table)
                seq.prefill_pos += chunk
                seq.kv_len = kv_end
                seq.num_cached_tokens = seq.kv_len
                token_ids.append(
                    0 if seq.prefill_pos >= len(seq) else None
                )
            events = sch.postprocess(batch, token_ids)
            for seq, _ in events:
                assert seq.kv_len <= sch.block_manager.max_pages_for(seq) * sch.block_size
        else:
            compress_seqs = [s for s in batch if s.require_compress]
            if compress_seqs:
                for seq in compress_seqs:
                    limit = sch.block_manager.max_pages_for(seq)
                    assert seq.compress_pages == limit
                    assert len(seq.new_block_table) == limit
                sch.postprocess(compress_seqs)
                compression_events += len(compress_seqs)
            for seq in batch:
                limit = sch.block_manager.max_pages_for(seq)
                logical = seq.kv_len
                assert logical < limit * sch.block_size
                block_idx = logical // sch.block_size
                assert block_idx < len(seq.block_table)
                seq.kv_len = logical + 1
                seq.prefill_pos = len(seq)
                seq.num_cached_tokens = seq.kv_len
            sch.postprocess(batch, [0] * len(batch))
        check_bm_invariants(sch, total_blocks)
        for seq in seqs:
            assert seq.kv_len <= sch.block_manager.max_pages_for(seq) * sch.block_size
    return compression_events, steps


@pytest.mark.parametrize(
    "length,expected",
    [
        (0, 2),
        (100, 2),
        (2000, 2),
        (2560, 2),
        (4000, 3),
        (10000, 7),
        (20000, 15),
    ],
)
def test_dynamic_page_formula(length, expected):
    bm = BlockManager(
        100,
        256,
        9,
        enable_prefix_cache=False,
        dynamic_ratio=0.2,
        min_cache_pages=2,
    )
    seq = Sequence(list(range(max(length, 1))))
    seq.num_tokens = length
    assert bm.max_pages_for(seq) == expected


def test_static_page_limit_when_ratio_zero():
    bm = BlockManager(100, 64, 5, enable_prefix_cache=False)
    seq = Sequence([1, 2, 3])
    assert bm.max_pages_for(seq) == 5


@pytest.mark.parametrize("ratio,min_pages", [(0.0, 0), (0.2, 2), (0.5, 3)])
@pytest.mark.parametrize("budget", [1, 3, 5, 50])
@pytest.mark.parametrize("prompt_len", [1, 5, 13, 30, 80])
def test_chunked_prefill_dynamic_compression(ratio, min_pages, budget, prompt_len):
    cfg = make_config(
        block_size=4,
        budget=budget,
        ratio=ratio,
        min_pages=min_pages or (4),
    )
    sch = Scheduler(cfg)
    seq = Sequence(list(range(prompt_len)), SamplingParams(temperature=1.0, max_tokens=20))
    sch.add(seq)
    compression_events, _ = simulate_prefill_decode(sch, [seq])
    assert seq.is_finished
    assert sch.is_finished()
    assert len(sch.block_manager.used_block_ids) == 0
    if ratio > 0 and prompt_len > min_pages * cfg.kvcache_block_size:
        assert compression_events > 0


def test_persistent_session_reuses_kv_and_releases_state():
    cfg = make_config(block_size=4, budget=50, max_cache_blocks=2)
    sch = Scheduler(cfg)
    seq = Sequence(list(range(7)), SamplingParams(temperature=1.0, max_tokens=2))
    seq.session_id = "sess"
    seq.persistent = True
    sch.add(seq)
    simulate_prefill_decode(sch, [seq])
    # Turn finished but persistent sequence keeps its KV blocks.
    assert seq.is_finished
    assert seq.status == SequenceStatus.FINISHED
    assert len(seq.block_table) > 0
    assert len(sch.block_manager.used_block_ids) == len(seq.block_table)
    first_turn_tokens = list(seq.completion_token_ids)
    assert len(first_turn_tokens) == 2
    used_blocks_before = len(sch.block_manager.used_block_ids)

    # Start next turn by appending new prompt tokens.
    seq.append_prompt_tokens([9, 10])
    seq.status = SequenceStatus.WAITING
    seq.max_tokens = 3
    sch.add(seq)
    simulate_prefill_decode(sch, [seq])
    assert seq.is_finished
    assert len(seq.completion_token_ids) == 3
    assert len(sch.block_manager.used_block_ids) >= used_blocks_before

    sch.release(seq)
    assert len(sch.block_manager.used_block_ids) == 0
    check_bm_invariants(sch, 200)


def test_scheduler_abort_frees_waiting_and_running_state():
    cfg = make_config(block_size=4, budget=2, max_cache_blocks=2)
    sch = Scheduler(cfg)
    seq = Sequence(list(range(11)), SamplingParams(temperature=1.0, max_tokens=5))
    sch.add(seq)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [seq]
    # Abort while partial prefill is still waiting.
    assert sch.abort(seq)
    assert seq.is_finished
    assert len(sch.block_manager.used_block_ids) == 0
    check_bm_invariants(sch, 200)


class FakeTokenizer:
    def __init__(self, mapping):
        self.mapping = mapping

    def decode(self, token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(self.mapping.get(t, "") for t in token_ids)


def test_incremental_detokenizer_stop_strings_and_holdback():
    tok = FakeTokenizer({1: "hel", 2: "lo ", 3: "wor", 4: "ld", 5: "<eos>"})
    detok = IncrementalDetokenizer(
        tok, skip_special_tokens=True, stop_strings=["world"], stop_token_ids=[5]
    )
    assert detok.add_token(1) == ("hel", False)
    assert detok.add_token(2) == ("lo ", False)
    # hold back partial stop prefix "wor" until resolved
    out, hit = detok.add_token(3)
    assert out == "" and not hit
    out, hit = detok.add_token(4)
    assert out == "" and hit
    assert detok.finish() == ""


def test_incremental_detokenizer_flushes_non_stop_text():
    tok = FakeTokenizer({1: "a", 2: "b", 3: "c"})
    detok = IncrementalDetokenizer(tok, stop_strings=["xyz"])
    assert detok.add_token(1) == ("a", False)
    assert detok.add_token(2) == ("b", False)
    assert detok.add_token(3) == ("c", False)
    assert detok.finish() == ""


def test_incremental_detokenizer_stop_token_id():
    tok = FakeTokenizer({1: "a", 2: "b"})
    detok = IncrementalDetokenizer(tok, stop_token_ids=[2])
    assert detok.add_token(1) == ("a", False)
    assert detok.add_token(2) == ("", True)
    assert detok.finish() == ""


def test_incremental_detokenizer_bounded_decode_work():
    class CountingTokenizer:
        def __init__(self):
            self.decoded_tokens = 0
            self.calls = 0

        def decode(
            self,
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ):
            self.calls += 1
            self.decoded_tokens += len(token_ids)
            return "".join(chr(65 + (int(t) % 26)) for t in token_ids)

    tok = CountingTokenizer()
    detok = IncrementalDetokenizer(tok)
    detok._decode_window = 16
    pieces = []
    for i in range(200):
        piece, hit = detok.add_token(i)
        assert not hit
        pieces.append(piece)
    expected = "".join(chr(65 + (i % 26)) for i in range(200))
    assert "".join(pieces) == expected
    assert detok._decoded == expected
    # Windowed decoding should use far fewer token decodes than full-history
    # decoding at every step (200*201/2 = 20100).
    assert tok.decoded_tokens < 200 * 200 // 2


def test_request_handle_stream_and_abort():
    class FakeEngine:
        def __init__(self):
            self.aborted = []

        def abort_handle(self, handle, reason="abort"):
            self.aborted.append((handle.request_id, reason))
            return True

    engine = FakeEngine()
    handle = RequestHandle("req", seq=object(), engine=engine)
    handle.put(StreamEvent("req", [1], finished=False))
    handle.put(StreamEvent("req", [2], finished=True, finish_reason="length"))
    events = list(handle)
    assert [e.token_ids for e in events] == [[1], [2]]
    assert events[-1].finished and events[-1].finish_reason == "length"
    assert handle.finished and handle.finish_reason == "length"
    assert handle.abort("test_reason") is False
    assert engine.aborted == []
    active = RequestHandle("req2", seq=object(), engine=engine)
    assert active.abort("test_reason")
    assert engine.aborted == [("req2", "test_reason")]


def test_request_handle_terminal_event_is_committed_once():
    handle = RequestHandle("r", seq=object())
    assert handle.put(
        StreamEvent(
            "r", finished=True, finish_reason="error", error="compression failed"
        )
    )
    assert handle.put(
        StreamEvent("r", finished=True, finish_reason="abort")
    ) is False
    event = handle.get(timeout=0.1)
    assert event.finish_reason == "error"
    assert handle.finish_reason == "error"
    assert handle.error == "compression failed"
    assert handle.engine is None
    with pytest.raises(queue.Empty):
        handle.get(timeout=0.01)


def test_request_handle_backpressure_cancels_without_blocking():
    class FakeEngine:
        def __init__(self):
            self.aborts = []

        def abort_handle(self, handle, reason="abort"):
            self.aborts.append((handle.request_id, reason))
            return True

    engine = FakeEngine()
    handle = RequestHandle(
        "r",
        seq=object(),
        engine=engine,
        max_pending_events=2,
        max_pending_tokens=100,
    )
    assert handle.put(StreamEvent("r", [1]))
    assert handle.put(StreamEvent("r", [2]))
    assert handle.put(StreamEvent("r", [3])) is False
    assert engine.aborts == [("r", "backpressure")]
    assert handle.put(StreamEvent("r", [4])) is False
    assert handle.put(
        StreamEvent("r", finished=True, finish_reason="backpressure")
    )
    events = list(handle)
    assert [e.token_ids for e in events] == [[1], [2], []]
    assert events[-1].finish_reason == "backpressure"


def test_round_robin_chunked_prefill_batches_concurrent_prompts():
    cfg = make_config(block_size=4, budget=32, max_cache_blocks=6)
    sch = Scheduler(cfg)
    seqs = [
        Sequence(list(range(20)), SamplingParams(temperature=1.0, max_tokens=4))
        for _ in range(2)
    ]
    for seq in seqs:
        sch.add(seq)
    first_batch, is_prefill = sch.schedule()
    assert is_prefill
    # The first prompt finishes prefill; the second gets a partial chunk in
    # the same prefill step using the remaining token budget.
    assert len(first_batch) == 2
    assert [s.prefill_chunk_len for s in first_batch] == [20, 12]
    token_ids = []
    for seq in first_batch:
        seq.prefill_pos += seq.prefill_chunk_len
        seq.kv_len += seq.prefill_chunk_len
        token_ids.append(0 if seq.prefill_pos >= len(seq) else None)
    sch.postprocess(first_batch, token_ids)
    _, _ = simulate_prefill_decode(sch, seqs)
    assert all(seq.is_finished for seq in seqs)
    assert len(sch.block_manager.used_block_ids) == 0
