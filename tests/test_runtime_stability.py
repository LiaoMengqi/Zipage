import concurrent.futures
import pickle
import threading
from collections import defaultdict, deque
from itertools import count
from types import SimpleNamespace

import pytest
import torch

from zipage.engine.scheduler import Scheduler
from zipage.engine.memory_manager import MemoryManager
from zipage.engine.zipage_engine import AdmissionError, LLMEngine
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.sampling_params import SamplingParams
from zipage.servers.monitoring import engine_health


class _AliveThread:
    def is_alive(self):
        return True


class _DeadThread:
    def is_alive(self):
        return False


def test_scheduler_limits_max_num_seqs_by_max_concurrency():
    cfg = SimpleNamespace(
        max_num_seqs=16,
        max_concurrency=7,
        max_num_batched_tokens=64,
        eos=-999,
        num_kvcache_blocks=100,
        kvcache_block_size=256,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=5,
        score_window_tokens=16,
    )
    sch = Scheduler(cfg)
    assert sch.max_num_seqs == 7


def _bare_engine(max_sessions=1, replay_manager=None):
    eng = LLMEngine.__new__(LLMEngine)
    eng._command_lock = threading.RLock()
    eng._condition = threading.Condition(eng._command_lock)
    eng._request_handles = {}
    eng._seq_handles = {}
    eng._sessions = {}
    eng._session_active = {}
    eng._pending_commands = deque()
    eng._request_counter = count()
    eng.max_sessions = max_sessions
    eng.model_runner = SimpleNamespace(_replay_manager=replay_manager)
    eng.time_record = defaultdict(int)
    return eng


def test_add_request_rejects_new_sessions_when_capacity_is_full():
    eng = _bare_engine(max_sessions=1)
    sp = SimpleNamespace(temperature=1.0, max_tokens=8, ignore_eos=False, stop_token_ids=[])
    eng.add_request([1, 2], sp, request_id="a", stream=True, session_id="s1")
    with pytest.raises(AdmissionError) as exc_info:
        eng.add_request([1, 2], sp, request_id="b", stream=True, session_id="s2")
    assert exc_info.value.status_code == 429
    # Existing sessions may still accept their next turn.
    eng._session_active["s1"] = None
    assert eng.add_request(
        [3], sp, request_id="c", stream=True, session_id="s1"
    ) is not None


def test_add_request_rejects_when_recurrent_slots_full():
    replay = SimpleNamespace(rid_to_slot={11: 1}, max_active=1)
    eng = _bare_engine(max_sessions=4, replay_manager=replay)
    sp = SimpleNamespace(temperature=1.0, max_tokens=8, ignore_eos=False, stop_token_ids=[])
    with pytest.raises(AdmissionError):
        eng.add_request([1, 2], sp, request_id="a", stream=True, session_id=None)


def test_compress_worker_does_not_touch_scheduler():
    eng = LLMEngine.__new__(LLMEngine)
    calls = []
    eng.model_runner = SimpleNamespace(call=lambda *args: calls.append(args))
    elapsed = eng._compress_task([object()])
    assert elapsed >= 0.0
    assert len(calls) == 1 and calls[0][0] == "compress"


def test_compress_completion_is_postprocessed_on_serving_thread():
    eng = LLMEngine.__new__(LLMEngine)
    seen = []
    owner = threading.get_ident()
    eng.scheduler = SimpleNamespace(
        postprocess=lambda seqs: seen.append((threading.get_ident(), list(seqs)))
    )
    eng.time_record = defaultdict(int)
    eng._compress_task_seqs = ["seq"]
    eng.compress_task_event = threading.Event()
    eng.compress_task_event.set()
    eng.compress_future = SimpleNamespace(done=lambda: True, result=lambda: 0.125)
    assert eng._drain_compress_future(wait=False) is True
    assert seen == [(owner, ["seq"])]
    assert eng.compress_future is None
    assert not eng.compress_task_event.is_set()
    assert eng.time_record["compress_sum"] == 0.125


def test_engine_health_reports_error_and_dead_thread():
    assert engine_health(
        SimpleNamespace(_serve_error=None, _serve_thread=_AliveThread())
    )["status"] == "ok"
    dead = engine_health(
        SimpleNamespace(_serve_error=None, _serve_thread=_DeadThread())
    )
    assert dead["status"] == "error" and dead["serve_thread_alive"] is False
    failed = engine_health(
        SimpleNamespace(
            _serve_error=RuntimeError("boom"), _serve_thread=_AliveThread()
        )
    )
    assert failed["status"] == "error" and "boom" in failed["serve_error"]


def test_memory_manager_enforces_cpu_lru_and_gpu_staging_budgets():
    mm = MemoryManager(cpu_budget_bytes=100, gpu_transient_budget_bytes=50)
    assert mm.put(b"a", {"prefix_len": 1}, 60)
    assert mm.put(b"b", {"prefix_len": 2}, 60)
    assert [key for key, _ in mm.items()] == [b"b"]
    assert mm.cpu_used_bytes == 60
    assert mm.entries_evicted == 1
    assert not mm.put(b"huge", {"prefix_len": 3}, 101)
    assert mm.rejections == 1
    # LRU hit moves the entry to the most-recent position.
    lru = MemoryManager(cpu_budget_bytes=100)
    assert lru.put(b"a", {"prefix_len": 1}, 40)
    assert lru.put(b"b", {"prefix_len": 2}, 40)
    assert lru.get(b"a") is not None  # touches a; b is now the LRU victim
    assert lru.put(b"c", {"prefix_len": 3}, 40)
    assert lru.get(b"a") is not None and lru.get(b"c") is not None
    assert lru.get(b"b") is None
    # GPU staging bytes are a separate hard budget.
    assert mm.reserve_gpu(30)
    assert not mm.reserve_gpu(30)
    mm.release_gpu(30)
    assert mm.gpu_transient_used_bytes == 0


def test_memory_manager_rejected_replacement_preserves_old_entry():
    mm = MemoryManager(cpu_budget_bytes=100)
    old = {"prefix_len": 1}
    assert mm.put(b"a", old, 60)
    # A too-large replacement must not remove the still-valid old entry.
    assert not mm.put(b"a", {"prefix_len": 2}, 101)
    assert dict(mm.items())[b"a"] is old
    assert mm.cpu_used_bytes == 60
    assert mm.entries_evicted == 0
    assert mm.rejections == 1

    # A valid larger replacement skips its own older copy and evicts another
    # LRU entry only after accounting for the replaced entry's bytes.
    assert mm.put(b"b", {"prefix_len": 3}, 40)
    replacement = {"prefix_len": 4}
    assert mm.put(b"a", replacement, 70)
    # b was the LRU victim; the old a was never chosen as a victim.
    items = dict(mm.items())
    assert b"a" in items
    assert b"b" not in items
    assert items[b"a"] is replacement
    assert mm.cpu_used_bytes == 70
    assert mm.entries_evicted == 1


def test_scheduler_reset_drops_queues_and_rebuilds_block_pool():
    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_concurrency=4,
        max_num_batched_tokens=8,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=3,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    seq = Sequence(list(range(20)), SamplingParams(temperature=1.0, max_tokens=4))
    sch.add(seq)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch
    sch.reset()
    assert not sch.waiting and not sch.running
    bm = sch.block_manager
    assert not bm.used_block_ids
    assert len(bm.free_block_ids) == 16
    assert all(block.ref_count == 0 for block in bm.blocks)


def test_scheduler_caps_active_sequences_across_running_and_waiting():
    cfg = SimpleNamespace(
        max_num_seqs=2,
        max_concurrency=2,
        max_num_batched_tokens=64,
        eos=-999,
        num_kvcache_blocks=64,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=8,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=4,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    first = [Sequence([1, 2, 3, 4], sp), Sequence([5, 6, 7, 8], sp)]
    for seq in first:
        sch.add(seq)
    seqs, is_prefill = sch.schedule()
    assert is_prefill and len(seqs) == 2
    # The prefill step moves both sequences to running; two new requests wait.
    assert len(sch.running) == 2
    later = [Sequence([9, 10, 11, 12], sp), Sequence([13, 14, 15, 16], sp)]
    for seq in later:
        sch.add(seq)
    # Alternation gives the running decodes a turn first.
    seqs, is_prefill = sch.schedule()
    assert not is_prefill
    # Running is at max_num_seqs: no new sequence may be started.
    seqs, is_prefill = sch.schedule()
    assert not is_prefill
    assert set(id(s) for s in seqs) <= {id(s) for s in first}
    assert len(sch.running) == 2
    assert all(seq in sch.waiting for seq in later)
    # After one running sequence finishes, a waiting request can start.
    first[0].max_tokens = 1
    sch.postprocess([first[0]], [999])
    assert len(sch.running) == 1
    seqs, is_prefill = sch.schedule()
    assert is_prefill and seqs and seqs[0] is later[0]
    assert len(sch.running) <= 2


def test_scheduler_does_not_starve_partial_prefills_behind_new_request():
    cfg = SimpleNamespace(
        max_num_seqs=2,
        max_concurrency=2,
        max_num_batched_tokens=2,
        eos=-999,
        num_kvcache_blocks=64,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=8,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=4,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    seqs = [Sequence(list(range(i * 8, i * 8 + 8)), sp) for i in range(3)]
    for seq in seqs:
        sch.add(seq)
    # With three chunked prompts, max_num_seqs=2 is already occupied by the
    # two partially-prefilled sequences; the trailing new prompt must not
    # block them forever.
    for _ in range(4):
        batch, is_prefill = sch.schedule()
        assert is_prefill and batch
        assert all(s is not seqs[2] for s in batch)
    assert len(sch.running) <= 2


@pytest.mark.parametrize("cache_aware", [True, False])
def test_scheduler_never_windows_out_active_partial_prefill(cache_aware):
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=4,
        eos=-999,
        num_kvcache_blocks=64,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=8,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=4,
        score_window_tokens=2,
        cache_aware_waiting=cache_aware,
        cache_aware_window=8,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    active = Sequence(list(range(20)), sp)
    sch.add(active)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [active]
    assert active in sch.waiting and active.block_table
    for i in range(9):
        sch.add(Sequence([100 + i, 200 + i, 300 + i, 400 + i], sp))
    batch, is_prefill = sch.schedule()
    assert is_prefill and active in batch
    # Round-robin put the active partial behind more than a full window of
    # blocked new requests; it must still be picked next.
    assert list(sch.waiting).index(active) >= 8
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [active]


def test_scheduler_prefers_waiting_requests_with_reusable_prefix():
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=64,
        eos=-999,
        num_kvcache_blocks=64,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=16,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=4,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    a = Sequence(list(range(40)), sp)
    b = Sequence(list(range(100, 140)), sp)
    c = Sequence(list(range(200, 240)), sp)
    a.prefix_cache_len = 0
    b.prefix_cache_len = 8
    c.prefix_cache_len = 16
    for seq in (a, b, c):
        sch.add(seq)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [c]


def test_scheduler_prioritizes_higher_priority_then_cache_affinity():
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=64,
        eos=-999,
        num_kvcache_blocks=64,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=16,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=4,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    low = Sequence(list(range(40)), SamplingParams(temperature=1.0, max_tokens=4, priority=0))
    normal = Sequence(list(range(100, 140)), SamplingParams(temperature=1.0, max_tokens=4, priority=5))
    high = Sequence(list(range(200, 240)), SamplingParams(temperature=1.0, max_tokens=4, priority=5))
    low.prefix_cache_len = 32
    normal.prefix_cache_len = 0
    high.prefix_cache_len = 16
    for seq in (low, normal, high):
        sch.add(seq)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [high]


def test_scheduler_preemption_prefers_lowest_priority_and_skips_higher():
    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_concurrency=4,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=8,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = lambda p: SamplingParams(temperature=1.0, max_tokens=4, priority=p)
    low = Sequence([1], sp(0))
    high = Sequence([2], sp(5))
    equal = Sequence([3], sp(2))
    current = Sequence([4], sp(2))
    sch.running = deque([low, high, equal])
    assert sch._select_preemption_victim(current) == ("running", 0)
    low.require_compress = True
    # The high-priority request is never preempted for a lower/equal one.
    assert sch._select_preemption_victim(current) == ("running", 2)
    high.priority = 0
    current.priority = -1
    # All remaining preemptible requests are higher priority than current.
    low.require_compress = True
    high.priority = 5
    equal.priority = 5
    assert sch._select_preemption_victim(current) is None


def test_scheduler_reclaims_partial_prefill_when_no_page_is_free():
    cfg = SimpleNamespace(
        max_num_seqs=2,
        max_concurrency=2,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=3,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=8)
    a = Sequence([1, 2, 3], sp)
    b = Sequence(list(range(12)), sp)
    sch.add(a)
    sch.add(b)
    batch, is_prefill = sch.schedule()
    assert is_prefill and set(batch) == {a, b}
    for seq in batch:
        seq.prefill_pos += seq.prefill_chunk_len
        seq.kv_len += seq.prefill_chunk_len
        seq.num_cached_tokens = seq.kv_len
    sch.postprocess(batch, [None] * len(batch))
    assert not sch.block_manager.free_block_ids
    assert a.kv_len == 3 and b.kv_len == 8

    # Decode A fills its first page; B is a waiting partial prefill holding
    # the other two pages and neither request has reached compression.
    batch, is_prefill = sch.schedule()
    assert not is_prefill and batch == [a]
    a.kv_len += 1
    a.prefill_pos = len(a)
    sch.postprocess(batch, [123])
    assert a.kv_len == 4

    # The old scheduler returned an empty batch forever here.  B must now be
    # treated as a preemption victim so A can obtain a fresh page.
    batch, is_prefill = sch.schedule()
    assert batch and not is_prefill and a in batch
    assert sch.preempt_count == 1
    assert b in sch.waiting and not b.block_table and b.kv_len == 0


def test_scheduler_preempts_running_for_higher_priority_waiting():
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp0 = SamplingParams(temperature=1.0, max_tokens=8, priority=0)
    sp5 = SamplingParams(temperature=1.0, max_tokens=8, priority=5)
    low = Sequence(list(range(8)), sp0)
    assert sch.block_manager.ensure_prefill_blocks(low, 4)
    low.prefill_pos = 4
    low.kv_len = 4
    low.status = SequenceStatus.RUNNING
    sch.running.append(low)
    high = Sequence([100, 101, 102, 103], sp5)
    sch.add(high)
    batch, is_prefill = sch.schedule()
    assert is_prefill and high in batch
    assert low in sch.waiting
    assert sch.preempt_count == 1
    assert low.preemptions == 1


def test_engine_scheduler_limit_reserves_replay_slots_for_idle_sessions():
    eng = LLMEngine.__new__(LLMEngine)
    eng._base_scheduler_max_num_seqs = 8
    eng.scheduler = SimpleNamespace(max_num_seqs=8)
    eng.model_runner = SimpleNamespace(
        _replay_manager=SimpleNamespace(max_active=8)
    )
    eng._sessions = {"a": object(), "b": object(), "c": object()}
    eng._session_active = {"a": None, "b": None, "c": "active-request"}
    eng._refresh_scheduler_limit()
    # Two idle sessions still own ReplaySSM slots.
    assert eng.scheduler.max_num_seqs == 6
    eng._session_active["c"] = None
    eng._refresh_scheduler_limit()
    assert eng.scheduler.max_num_seqs == 5


def test_scheduler_reserves_free_page_for_running_decode():
    cfg = SimpleNamespace(
        max_num_seqs=2,
        max_concurrency=2,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=2,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    running = Sequence(list(range(8)), sp)
    assert sch.block_manager.ensure_prefill_blocks(running, 4)
    running.prefill_pos = 4
    running.kv_len = 4
    running.status = SequenceStatus.RUNNING
    sch.running.append(running)
    assert len(sch.block_manager.free_block_ids) == 1
    waiting = Sequence(list(range(8)), sp)
    sch.add(waiting)
    batch, is_prefill = sch.schedule()
    # The only free page is reserved for the running decode's next page.
    assert not is_prefill
    assert waiting in sch.waiting and not waiting.block_table


def test_scheduler_counts_preemptions():
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=8,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    seq = Sequence(list(range(8)), sp)
    sch.block_manager.ensure_prefill_blocks(seq, 4)
    sch.running.append(seq)
    sch.preempt(seq)
    assert sch.preempt_count == 1
    assert seq.preemptions == 1
    assert seq in sch.waiting


def test_explicit_reset_restarts_dead_serve_thread():
    eng = LLMEngine.__new__(LLMEngine)
    eng._serve_thread = SimpleNamespace(is_alive=lambda: False)
    eng._serve_error = RuntimeError("serve died")
    calls = []
    eng._drain_compress_future = lambda wait=True: False
    eng._reset_internal = lambda: calls.append("reset")
    eng.start = lambda: calls.append("start")
    assert eng.reset() is True
    assert calls == ["reset", "start"]
    assert eng._serve_error is None


def test_scheduler_mixes_running_decode_with_prefill_when_enabled():
    cfg = SimpleNamespace(
        max_num_seqs=2,
        max_concurrency=2,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
        enable_mixed_chunk=True,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=8)
    running = Sequence(list(range(8)), sp)
    assert sch.block_manager.ensure_prefill_blocks(running, 4)
    running.prefill_pos = 4
    running.kv_len = 4
    running.status = SequenceStatus.RUNNING
    sch.running.append(running)
    waiting = Sequence([100, 101, 102, 103], sp)
    sch.add(waiting)
    batch, is_prefill = sch.schedule()
    assert is_prefill
    assert waiting in batch and running in batch
    assert waiting.prefill_chunk_len == 4
    assert running.prefill_chunk_len == 1
    assert running._mixed_decode is True
    assert sch.last_mixed_decode_count == 1


def test_engine_reset_clears_requests_sessions_metrics_and_calls_callbacks():
    eng = LLMEngine.__new__(LLMEngine)
    eng._command_lock = threading.RLock()
    eng._condition = threading.Condition(eng._command_lock)
    eng._request_handles = {}
    eng._seq_handles = {}
    eng._sessions = {"s": object()}
    eng._session_active = {"s": None}
    eng._pending_commands = deque(["queued"])
    calls = []
    eng.model_runner = SimpleNamespace(reset_state=lambda: calls.append("model"))
    eng.scheduler = SimpleNamespace(reset=lambda: calls.append("scheduler"))
    eng.time_record = defaultdict(int, {"prefill_sum": 1.5})
    eng._monitor_state = eng._new_monitor_state()
    eng._reset_callbacks = [lambda: calls.append("server")]
    eng.compress_future = None
    eng._compress_task_seqs = None
    eng.compress_task_event = threading.Event()
    eng.compress_task_event.set()
    eng.run_future = object()
    eng._request_counter = count(10)
    eng._spec_serial_rr = 3
    eng._reset_internal()
    assert calls == ["model", "scheduler", "server"]
    assert not eng._sessions and not eng._session_active and not eng._pending_commands
    assert not eng.time_record
    assert eng.run_future is None
    assert not eng.compress_task_event.is_set()
    assert next(eng._request_counter) == 0
    assert eng._spec_serial_rr == 0


def test_evict_idle_session_prefers_lru_and_skips_active_session():
    eng = LLMEngine.__new__(LLMEngine)
    eng._condition = threading.Condition(threading.RLock())
    eng._sessions = {
        "old": SimpleNamespace(request_id=1),
        "new": SimpleNamespace(request_id=2),
        "active": SimpleNamespace(request_id=3),
    }
    eng._session_active = {"old": None, "new": None, "active": "req"}
    eng._session_last_used = {"old": 1.0, "new": 2.0, "active": 100.0}
    calls = []
    eng.close_session = lambda sid, reason="abort": calls.append((sid, reason)) or True
    assert eng._evict_idle_session() is True
    assert calls == [("old", "evicted")]

    eng._session_last_used["old"] = 200.0
    replay = SimpleNamespace(rid_to_slot={2: 1, 3: 2})
    calls.clear()
    assert eng._evict_idle_session(replay_manager=replay, require_slot=True)
    # "active" holds a slot but is skipped; "new" is the LRU idle slot holder.
    assert calls == [("new", "evicted")]


def test_block_manager_prefix_hash_registry_is_lru_bounded():
    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_concurrency=4,
        max_num_batched_tokens=8,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=True,
        dynamic_cache_ratio=0.0,
        min_cache_pages=3,
        score_window_tokens=2,
    )
    bm = Scheduler(cfg).block_manager
    bm.max_hash_entries = 3
    for h in range(5):
        bm._store_hash(h, h)
    assert list(bm.hash_to_block_id) == [2, 3, 4]
    bm._store_hash(3, 3)
    assert list(bm.hash_to_block_id) == [2, 4, 3]


def test_normalize_engine_kwargs_maps_legacy_compression_and_rejects_unknown():
    from dataclasses import fields

    from zipage.config import (
        CompressionConfig,
        Config,
        normalize_engine_kwargs,
    )

    config_fields = {field.name for field in fields(Config)}
    normalized = normalize_engine_kwargs(
        {
            "query_cache_len": 8,
            "use_redudancy": True,
            "max_num_seqs": 4,
            "enable_log": True,
            "port": 2333,
        },
        config_fields,
    )
    assert normalized["max_num_seqs"] == 4
    assert normalized["compression"].score_window_tokens == 8
    assert normalized["compression"].use_redundancy is True
    assert "enable_log" not in normalized
    with pytest.raises(TypeError, match="unexpected"):
        normalize_engine_kwargs({"not_a_field": 1}, config_fields)
    with pytest.raises(TypeError, match="either compression"):
        normalize_engine_kwargs(
            {"compression": CompressionConfig(), "query_cache_len": 8},
            config_fields,
        )


def test_priority_preemption_threshold_and_per_request_limit():
    def make_scheduler(threshold=0, max_preemptions=0):
        cfg = SimpleNamespace(
            max_num_seqs=1,
            max_concurrency=1,
            max_num_batched_tokens=16,
            eos=-999,
            num_kvcache_blocks=16,
            kvcache_block_size=4,
            max_cache_blocks_per_seq=4,
            enable_prefix_cache=False,
            dynamic_cache_ratio=0.0,
            min_cache_pages=2,
            score_window_tokens=2,
            priority_preemption_threshold=threshold,
            max_preemptions_per_request=max_preemptions,
        )
        sch = Scheduler(cfg)
        low = Sequence(
            list(range(8)),
            SamplingParams(temperature=1.0, max_tokens=8, priority=0),
        )
        assert sch.block_manager.ensure_prefill_blocks(low, 4)
        low.prefill_pos = 4
        low.kv_len = 4
        low.status = SequenceStatus.RUNNING
        sch.running.append(low)
        high = Sequence(
            [100, 101, 102, 103],
            SamplingParams(temperature=1.0, max_tokens=8, priority=5),
        )
        sch.add(high)
        return sch, low, high

    sch, low, high = make_scheduler(threshold=5)
    batch, is_prefill = sch.schedule()
    assert not is_prefill and low in batch
    assert high in sch.waiting and sch.preempt_count == 0

    sch, low, high = make_scheduler(threshold=4)
    batch, is_prefill = sch.schedule()
    assert is_prefill and high in batch
    assert low in sch.waiting and sch.preempt_count == 1

    sch, low, high = make_scheduler(max_preemptions=2)
    low.preemptions = 2
    batch, is_prefill = sch.schedule()
    assert not is_prefill and low in batch
    assert high in sch.waiting and sch.preempt_count == 0


def test_scheduler_skips_unallocatable_new_request_and_tries_next():
    cfg = SimpleNamespace(
        max_num_seqs=2,
        max_concurrency=2,
        max_num_batched_tokens=8,
        eos=-999,
        num_kvcache_blocks=1,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=1,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp_low = SamplingParams(temperature=1.0, max_tokens=8, priority=0)
    sp_high = SamplingParams(temperature=1.0, max_tokens=8, priority=5)
    active = Sequence(list(range(10)), sp_low)
    assert sch.block_manager.ensure_prefill_blocks(active, 4)
    active.kv_len = 2
    active.prefill_pos = 2
    sch.waiting.append(active)
    assert not sch.block_manager.free_block_ids
    blocked = Sequence([100, 101, 102, 103], sp_high)
    sch.add(blocked)
    batch, is_prefill = sch.schedule()
    # The high-priority new request cannot allocate without any free page;
    # it must be skipped for this pass so the active continuation can run.
    assert is_prefill and batch == [active]
    assert blocked in sch.waiting


def test_failed_async_compression_clears_future_and_fails_sequence():
    eng = LLMEngine.__new__(LLMEngine)
    eng._condition = threading.Condition(threading.RLock())
    eng._sessions = {}
    eng._session_active = {}
    eng._session_last_used = {}
    eng._session_evict_callbacks = []
    eng._seq_handles = {}
    eng._request_handles = {}
    eng.time_record = defaultdict(int)
    eng._record_finished_metrics = lambda seq, request_id: None
    seq = Sequence([1, 2], SamplingParams(temperature=1.0, max_tokens=4))
    seq.status = SequenceStatus.RUNNING
    seq.session_id = "s"
    eng._sessions["s"] = seq
    eng._session_active["s"] = "rid"
    callbacks = []
    eng._session_evict_callbacks = [lambda sid: callbacks.append(sid)]
    events = []

    class Handle:
        request_id = "rid"
        finished = False

        def put(self, event):
            events.append(event)

    handle = Handle()
    handle.seq = seq
    eng._seq_handles[seq.request_id] = handle
    eng._request_handles[handle.request_id] = handle
    released = []
    eng.scheduler = SimpleNamespace(
        release=lambda s: released.append(s),
        postprocess=lambda seqs: (_ for _ in ()).throw(
            AssertionError("postprocess must not run for failed compression")
        ),
    )
    eng.model_runner = SimpleNamespace(
        free_request_states=lambda ids: released.append(("free", list(ids)))
    )
    future = concurrent.futures.Future()
    future.set_exception(RuntimeError("kernel exploded"))
    eng.compress_future = future
    eng._compress_task_seqs = [seq]
    eng.compress_task_event = threading.Event()
    eng.compress_task_event.set()
    assert eng._drain_compress_future(wait=True) is True
    assert eng.compress_future is None
    assert eng._compress_task_seqs is None
    assert not eng.compress_task_event.is_set()
    assert eng.time_record["compress_errors"] == 1
    assert seq.is_finished and seq.finish_reason == "error"
    assert "s" not in eng._sessions and "s" not in eng._session_active
    assert callbacks == ["s"]
    assert events and events[0].finished and events[0].error
    assert "compression failed" in events[0].error
    assert not eng._seq_handles and not eng._request_handles


def test_sequence_pickle_roundtrip_preserves_worker_fields():
    seq = Sequence(
        list(range(20)),
        SamplingParams(temperature=0.3, max_tokens=17, priority=5),
    )
    seq.request_id = 777
    seq.score_block_table = [101, 102]
    seq._mixed_decode = True
    seq.block_to_release = [9]
    seq.require_compress = True
    seq.compressed = True
    seq.prefilled = True
    seq.last_token = 99
    seq.prefill_pos = 19
    seq.kv_len = 18
    seq.prefill_chunk_len = 1
    seq.session_id = "session-x"

    clone = pickle.loads(pickle.dumps(seq))
    assert clone.request_id == 777
    assert clone.score_block_table == [101, 102]
    assert clone._mixed_decode is True
    assert clone.block_to_release == [9]
    assert clone.require_compress is True and clone.compressed is True
    assert clone.session_id == "session-x"
    assert clone.temperature == 0.3 and clone.max_tokens == 17
    assert clone.priority == 5
    assert clone.last_token == 99
    assert clone.token_ids == []  # deliberately omitted for prefilled worker
    assert clone.input_tokens == [99]

    fresh = Sequence(list(range(100)), SamplingParams(temperature=0.7))
    fresh_clone = pickle.loads(pickle.dumps(fresh))
    assert fresh_clone.request_id == fresh.request_id
    assert fresh_clone.token_ids == []
    assert fresh_clone.input_tokens == fresh.token_ids
    assert fresh_clone.score_block_table == []


def test_sequence_pickle_only_ships_current_prefill_chunk():
    seq = Sequence(
        list(range(100000)), SamplingParams(temperature=1.0, max_tokens=4)
    )
    seq.prefill_pos = 512
    seq.prefill_chunk_len = 256
    blob = pickle.dumps(seq)
    clone = pickle.loads(blob)
    assert clone.input_tokens == list(range(512, 768))
    assert clone.token_ids == []
    assert len(blob) < 50_000


def test_concurrent_reset_commands_notify_all_and_reset_once():
    eng = LLMEngine.__new__(LLMEngine)
    eng._condition = threading.Condition(threading.RLock())
    eng._pending_commands = deque()
    first = threading.Event()
    second = threading.Event()
    eng._pending_commands.extend([("reset", first), ("reset", second)])
    resets = []
    eng._drain_compress_future = lambda wait: None
    eng._reset_internal = lambda: resets.append(1)
    eng._apply_pending_commands()
    assert first.is_set() and second.is_set()
    assert resets == [1]
    assert not eng._pending_commands


def test_forced_score_budget_rejects_sink_plus_window_over_capacity():
    from zipage.config import CompressionConfig, validate_forced_score_budget

    cfg = SimpleNamespace(
        dynamic_cache_ratio=0.0,
        max_cache_blocks_per_seq=1,
        kvcache_block_size=256,
        compression=CompressionConfig(
            use_attention_sink=True,
            sink_len=4,
            score_window_tokens=256,
        ),
    )
    with pytest.raises(ValueError, match="forced retention exceeds"):
        validate_forced_score_budget(cfg)
    cfg.compression.score_window_tokens = 252
    validate_forced_score_budget(cfg)


def test_spec_verify_score_rows_only_keep_latest_window(monkeypatch):
    from zipage.engine import model_runner as mr

    runner = object.__new__(mr.ModelRunner)
    runner.block_size = 4
    runner.score_window_tokens = 4
    runner.num_kv_layers = 1
    runner.attn_score_cache = torch.zeros(1)
    runner.kv_cache = torch.zeros(1, 1, 1, 1, 1)
    runner._verify_vars = {
        "q_capture": torch.zeros(1, 3, 1, 1),
        "block_tables": torch.tensor([[0, 1]], dtype=torch.int32),
        "score_block_tables": torch.tensor([[2, 3]], dtype=torch.int32),
    }
    captured = {}

    def fake_apply(
        q,
        k,
        score,
        block_tables,
        score_block_tables,
        row_q,
        row_batch,
        row_slots,
        scale,
        block_size,
        tail_start,
    ):
        captured["rows"] = row_q.tolist()
        captured["slots"] = row_slots.tolist()

    monkeypatch.setattr(mr, "attn_score_rows_apply", fake_apply)
    runner._apply_verify_attn_scores_batch([object()], [3], [3], 3)
    # Last accepted token is logical slot 5 in block 1; the page-crossing
    # logical slot 3 from the old window must not be accumulated.
    assert captured == {"rows": [1, 2], "slots": [4, 5]}


def test_sampling_params_rejects_nonpositive_max_tokens_and_allows_greedy():
    with pytest.raises(ValueError, match="max_tokens"):
        SamplingParams(max_tokens=0)
    with pytest.raises(ValueError, match="max_tokens"):
        SamplingParams(max_tokens=-1)
    with pytest.raises(ValueError, match="temperature"):
        SamplingParams(temperature=-0.1)
    assert SamplingParams(temperature=0.0).temperature == 0.0


def test_last_n_completion_tokens_is_a_bounded_completion_window():
    seq = Sequence(
        [1, 2, 3], SamplingParams(temperature=1.0, max_tokens=100)
    )
    assert seq.last_n_completion_tokens(4) == []
    seq.append_token(100)
    assert seq.last_n_completion_tokens(4) == [100]
    for token in range(101, 137):
        seq.append_token(token)
    assert seq.last_n_completion_tokens(32) == seq.token_ids[-32:]
    assert len(seq.last_n_completion_tokens(32)) == 32
    assert seq.last_n_completion_tokens(0) == []


def test_scheduler_stops_at_max_tokens_even_if_count_overshoots():
    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_concurrency=4,
        max_num_batched_tokens=8,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    sp = SamplingParams(temperature=1.0, max_tokens=1)
    seq = Sequence([1, 2, 3], sp)
    seq.status = SequenceStatus.RUNNING
    sch.running.append(seq)
    sch.postprocess([seq], [100])
    assert seq.is_finished and seq.finish_reason == "length"
    assert seq.num_completion_tokens == 1

    spec_seq = Sequence([1, 2, 3], sp)
    sch.running.append(spec_seq)
    sch.postprocess_spec(spec_seq, [101])
    assert spec_seq.is_finished and spec_seq.finish_reason == "length"


def test_sampler_mixed_temperature_keeps_greedy_row_exact():
    from zipage.layers.sampler import Sampler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampler = Sampler()
    logits = torch.tensor(
        [[0.0, 3.0, 2.0], [0.0, 3.0, 2.0]], device=device
    )
    temperatures = torch.tensor([0.0, 1.0], device=device)
    out = sampler(logits, temperatures, None, greedy=False)
    assert out[0].item() == 1


def test_engine_exit_releases_runner_and_unregisters_atexit():
    import atexit
    import gc
    import weakref

    class DummyRunner:
        def call(self, method):
            pass

    engine = LLMEngine.__new__(LLMEngine)
    engine._exited = False
    engine._exiting = False
    engine.stop = lambda: None
    engine.executor = SimpleNamespace(shutdown=lambda wait: None)
    runner = DummyRunner()
    runner_ref = weakref.ref(runner)
    engine.model_runner = runner
    engine.ps = []
    engine._prefix_state = SimpleNamespace(model_runner=runner)
    atexit.register(engine.exit)
    engine.exit()
    assert engine._exited is True
    assert not hasattr(engine, "model_runner")
    assert engine._prefix_state is None
    del engine, runner
    gc.collect()
    assert runner_ref() is None


def test_engine_exit_timeout_leaves_retryable_state():
    engine = LLMEngine.__new__(LLMEngine)
    engine._exited = False
    engine._exiting = False

    def timeout():
        raise TimeoutError("Serving thread is still running")

    engine.stop = timeout
    with pytest.raises(TimeoutError):
        engine.exit()
    assert engine._exited is False
    assert engine._exiting is False


def test_engine_stop_raises_when_serve_thread_does_not_join():
    engine = LLMEngine.__new__(LLMEngine)
    engine._stop_event = threading.Event()
    engine._condition = threading.Condition(threading.RLock())
    engine._serve_thread = SimpleNamespace(
        is_alive=lambda: True,
        join=lambda timeout: None,
    )
    with pytest.raises(TimeoutError, match="Serving thread"):
        engine.stop()


def test_engine_rejects_new_requests_after_serve_failure():
    engine = LLMEngine.__new__(LLMEngine)
    engine._condition = threading.Condition(threading.RLock())
    engine._request_handles = {}
    engine._serve_error = RuntimeError("serve died")
    engine._exited = False
    with pytest.raises(RuntimeError, match="reset required"):
        engine.add_request(
            [1],
            SamplingParams(temperature=1.0, max_tokens=4),
            request_id="new",
        )


def test_metrics_separate_prefix_hits_compute_and_recompute():
    engine = LLMEngine.__new__(LLMEngine)
    engine.time_record = defaultdict(int)
    engine._monitor_state = engine._new_monitor_state()
    seq = Sequence(
        list(range(10000)),
        SamplingParams(temperature=1.0, max_tokens=4),
    )
    seq.prefix_hit_tokens = 8000
    seq._turn_prefill_tokens = 12000
    seq._recompute_tokens = 10000
    seq.time_arrived = 1.0
    seq.time_prefilled = 1.1
    seq.time_finished = 2.0
    engine._record_finished_metrics(seq, "r")
    metrics = engine.get_monitor_metrics()
    assert metrics["prefix_hit_tokens_total"] == 8000
    assert metrics["prefill_compute_tokens_total"] == 12000
    assert metrics["recompute_tokens_total"] == 10000
    assert metrics["recent"][0]["prefix_hit_tokens"] == 8000
    assert metrics["recent"][0]["recompute_tokens"] == 10000


def test_verify_commit_source_cache_is_per_slot_and_length():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner._linear_state_modules = [
        SimpleNamespace(layer_idx=0, replayssm_enabled=False)
    ]
    runner._verify_buffers = {
        "rec": [torch.zeros(8, 8, 1)],
        "conv": [torch.zeros(8, 8, 1)],
    }
    runner._commit_src_cache = {}
    ps_a = [1, 3, 2, 5, 4, 1, 2, 3]
    rec_a, conv_a = runner._get_verify_commit_src_refs(ps_a)
    assert len(rec_a) == len(conv_a) == len(ps_a)
    assert set(runner._commit_src_cache) == {
        (i, p) for i, p in enumerate(ps_a)
    }
    # A different acceptance permutation reuses per-slot entries instead of
    # creating a cache entry for the whole combination.
    ps_b = [3, 1, 2, 4, 5, 1, 3, 2]
    runner._get_verify_commit_src_refs(ps_b)
    assert len(runner._commit_src_cache) <= 8 + 8
    assert all(
        isinstance(key, tuple) and len(key) == 2
        for key in runner._commit_src_cache
    )


def test_free_request_states_only_evicts_that_request_cache():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner._state_refs_cache = {"a": ((), ()), "b": ((), ())}
    runner._real_linear_order_cache = {"a": ((), ()), "b": ((), ())}
    runner._slot_synced_rids = ["a", "b"]
    runner._commit_src_cache = {(0, 1): ((), ())}
    runner._slot_commit_dst_cache = {}
    runner.model = SimpleNamespace()
    runner.mtp_runner = None
    runner._replay_manager = None
    runner.free_request_states(["a"])
    assert set(runner._state_refs_cache) == {"b"}
    assert set(runner._real_linear_order_cache) == {"b"}
    assert runner._slot_synced_rids == [None, "b"]
    assert (0, 1) in runner._commit_src_cache


@pytest.mark.parametrize("cache_aware", [False, True])
def test_priority_preemption_schedules_triggering_request_first(cache_aware):
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
        cache_aware_waiting=cache_aware,
        cache_aware_window=1,
    )
    sch = Scheduler(cfg)
    low = Sequence(
        [1, 2, 3, 4],
        SamplingParams(temperature=1.0, max_tokens=4, priority=0),
    )
    high = Sequence(
        [5, 6, 7, 8],
        SamplingParams(temperature=1.0, max_tokens=4, priority=1),
    )
    low.status = SequenceStatus.RUNNING
    sch.running.append(low)
    sch.add(high)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [high]
    assert low in sch.waiting and low not in sch.running
    assert sch.preempt_count == 1


def test_priority_preemption_search_ignores_cache_aware_window_size():
    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
        cache_aware_waiting=True,
        cache_aware_window=8,
    )
    sch = Scheduler(cfg)
    low = Sequence(
        [1, 2, 3, 4],
        SamplingParams(temperature=1.0, max_tokens=4, priority=0),
    )
    low.status = SequenceStatus.RUNNING
    sch.running.append(low)
    for i in range(10):
        sch.add(
            Sequence(
                [10 + i],
                SamplingParams(temperature=1.0, max_tokens=4, priority=0),
            )
        )
    high = Sequence(
        [99, 100, 101, 102],
        SamplingParams(temperature=1.0, max_tokens=4, priority=5),
    )
    sch.add(high)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [high]


def test_preemption_queues_model_state_release_before_next_forward():
    cfg = SimpleNamespace(
        max_num_seqs=4,
        max_concurrency=4,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    seq = Sequence([1, 2, 3], SamplingParams(temperature=1.0, max_tokens=4))
    seq.status = SequenceStatus.RUNNING
    sch.running.append(seq)
    sch.preempt(seq)
    assert sch.preempted_request_ids == [seq.request_id]

    freed = []
    eng = LLMEngine.__new__(LLMEngine)
    eng.scheduler = sch
    eng.model_runner = SimpleNamespace(
        free_request_states=lambda ids: freed.append(list(ids))
    )
    eng._release_preempted_model_states()
    assert freed == [[seq.request_id]]
    assert sch.preempted_request_ids == []


def test_replay_prefill_finish_keeps_shared_cursor_for_all_layers():
    import torch
    from zipage.models.qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        ReplayStateManager,
    )

    manager = ReplayStateManager(max_active=1, max_spec_len=5, buffer_len=16)
    rid = 42
    manager.acquire(rid)
    manager.commit(rid, 3)
    slot = manager.slot(rid)
    assert manager.write_pos[slot] == 3
    new_state = torch.ones(2, 3, 4)
    for _ in range(3):
        layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
        layer.replayssm_enabled = True
        layer._replay_manager = manager
        layer._replay_checkpoint = torch.zeros(
            manager.total_slots, 2, 4, 3
        )
        layer._states = {}
        layer._replay_prefill_finish(rid, new_state)
        assert manager.write_pos[slot] == 3
    manager.reset_cursor(rid)
    assert manager.write_pos[slot] == 0


def test_replay_snapshot_materializes_nonzero_cursor():
    import torch
    from zipage.models.qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        ReplayStateManager,
    )

    manager = ReplayStateManager(max_active=1, max_spec_len=5, buffer_len=16)
    rid = 7
    manager.acquire(rid)
    manager.commit(rid, 3)
    slot = manager.slot(rid)
    layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    layer.replayssm_enabled = True
    layer._replay_manager = manager
    layer._states = {rid: {"conv": torch.zeros(4)}}
    layer.num_v_heads = 2
    layer.num_k_heads = 1
    layer.head_k_dim = 3
    layer.head_v_dim = 4
    ring = manager.ring_len
    slots = manager.total_slots
    layer._replay_checkpoint = torch.zeros(slots, 2, 4, 3)
    layer._replay_d = torch.ones(slots, 2, ring, 4)
    layer._replay_k = torch.ones(slots, 1, ring, 3)
    layer._replay_g = torch.zeros(slots, 2, ring)
    snap = layer.snapshot_gdn_state(rid)
    assert snap["write_pos"] == 0
    assert snap["cache_base"] == 0
    assert snap["is_flush"] == 0
    expected = layer._replay_materialize(slot).transpose(-1, -2)
    assert torch.allclose(snap["checkpoint"], expected)


def test_graph_buckets_include_max_batch_size():
    from zipage.engine.model_runner import ModelRunner

    assert ModelRunner._graph_buckets(3) == [1, 2, 3]
    assert ModelRunner._graph_buckets(5) == [1, 2, 4, 5]
    assert ModelRunner._graph_buckets(7) == [1, 2, 4, 7]
    assert ModelRunner._graph_buckets(8) == [1, 2, 4, 8]


def test_score_block_bytes_accounts_for_global_score_cache():
    from zipage.engine.model_runner import ModelRunner

    dtype = torch.bfloat16
    base = 32 * 256 * 8 * 4
    assert (
        ModelRunner._score_block_bytes(32, 256, 8, False, dtype) == base
    )
    assert (
        ModelRunner._score_block_bytes(32, 256, 8, True, dtype)
        == base + 32 * 256 * 8 * 2
    )


def test_ngram_draft_continues_search_after_short_candidate():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    seq = Sequence(
        [1, 2, 1, 1], SamplingParams(temperature=1.0, max_tokens=4)
    )
    assert runner._ngram_draft(seq, 2) == [2, 1]


def test_draft_reserves_capacity_for_bonus_token():
    from types import SimpleNamespace
    from zipage.engine.spec_draft import DraftRunner

    draft = DraftRunner.__new__(DraftRunner)
    draft.max_pages = 2
    draft.block_size = 4
    draft.max_T = 4
    draft._processed_len = 10
    draft._draft_kv_len = 4
    extras = []

    def sync(seq, target_prefix_len, extra_tokens):
        extras.append(extra_tokens)

    draft._sync_context = sync
    seq = SimpleNamespace(
        request_id=1,
        token_ids=list(range(11)),
    )
    assert draft.draft(seq, 4) is None
    assert extras == [5]


def test_draft_advance_one_rejects_kv_capacity_overflow():
    from zipage.engine.spec_draft import DraftRunner

    draft = DraftRunner.__new__(DraftRunner)
    draft.max_pages = 2
    draft.block_size = 4
    draft._draft_kv_len = 8
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        draft.advance_one(1)


def test_disable_speculation_releases_verify_and_draft_resources():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(speculative_tokens=4)
    runner.draft_runner = object()
    runner.mtp_runner = object()
    runner._verify_graphs = {"g": object()}
    runner._verify_vars = {"x": object()}
    runner._verify_buffers = {"rec": object()}
    runner._verify_host = {"x": object()}
    runner._verify_slot_ids = [1]
    runner._slot_synced_rids = [1]
    runner._spec_ws = {"x": object()}
    runner._spec_surv = object()
    runner._spec_last_k = 3
    runner._spec_steps = 2
    runner._disable_speculation()
    assert runner.config.speculative_tokens == 0
    assert runner.draft_runner is None
    assert runner.mtp_runner is None
    assert runner._verify_graphs == {}
    assert runner._verify_vars is None
    assert runner._verify_buffers is None
    assert runner._verify_host is None
    assert runner._verify_slot_ids is None
    assert runner._slot_synced_rids is None
    assert runner._spec_ws is None
    assert runner._spec_surv is None


def test_draft_init_restores_torch_defaults_after_failure():
    from zipage.engine.spec_draft import _restore_torch_defaults

    old_dtype = torch.get_default_dtype()
    old_device = torch.get_default_device()

    class Broken:
        @_restore_torch_defaults
        def __init__(self):
            torch.set_default_dtype(torch.float64)
            torch.set_default_device("cpu")
            raise RuntimeError("init failed")

    with pytest.raises(RuntimeError, match="init failed"):
        Broken()
    assert torch.get_default_dtype() == old_dtype
    assert torch.get_default_device() == old_device


def test_draft_layer_count_falls_back_for_plain_transformer():
    from types import SimpleNamespace
    from zipage.engine.spec_draft import DraftRunner

    assert DraftRunner._kv_layer_count(
        SimpleNamespace(num_hidden_layers=12)
    ) == 12
    assert DraftRunner._kv_layer_count(
        SimpleNamespace(
            layer_types=["full_attention", "linear_attention"] * 3
        )
    ) == 3


def test_draft_context_capacity_is_capped_by_draft_max_context():
    from types import SimpleNamespace
    from zipage.engine.spec_draft import DraftRunner

    target = SimpleNamespace(
        max_model_len=1_000_000,
        draft_max_context=4096,
    )
    assert DraftRunner._draft_max_pages(target, 4, 256) == 19
    target.draft_max_context = 0
    assert DraftRunner._draft_max_pages(target, 4, 256) > 1000


def test_draft_vocab_mismatch_is_rejected():
    from types import SimpleNamespace
    from zipage.engine.spec_draft import DraftRunner

    runner = DraftRunner.__new__(DraftRunner)
    runner.target_config = SimpleNamespace(
        hf_config=SimpleNamespace(vocab_size=152064),
        model=None,
    )
    with pytest.raises(ValueError, match="vocab_size mismatch"):
        runner._validate_vocab_compatibility(
            "draft", SimpleNamespace(vocab_size=128256)
        )
    runner.target_config.hf_config.vocab_size = 128256
    runner._validate_vocab_compatibility(
        "draft", SimpleNamespace(vocab_size=128256)
    )


def test_draft_snapshot_handles_empty_linear_state_lists():
    from zipage.engine.spec_draft import DraftRunner

    runner = DraftRunner.__new__(DraftRunner)
    runner.snap_rec = []
    runner.snap_conv = []
    runner.slot_states = []
    runner._snapshot(0)
    runner._restore_snapshot(0)


def test_mtp_normal_decode_protects_all_batch_page_tables():
    from collections import deque
    from zipage.engine.spec_mtp import MtpRunner, _MtpState

    runner = MtpRunner.__new__(MtpRunner)
    runner.block_size = 2
    runner.dtype = torch.float32
    runner.max_pages_width = 6
    runner.free_pages = deque()
    runner.used_pages = set(range(1, 7))
    runner._state_tick = 10
    a = _MtpState(
        block_table=[1, 2],
        ctx_len=4,
        last_hidden=torch.zeros(1),
        last_used=1,
    )
    b = _MtpState(
        block_table=[3, 4],
        ctx_len=4,
        last_hidden=torch.zeros(1),
        last_used=2,
    )
    c = _MtpState(
        block_table=[5, 6],
        ctx_len=4,
        last_hidden=torch.zeros(1),
        last_used=3,
    )
    runner.states = {10: a, 20: b, 30: c}
    entries = []

    def fake_append(items):
        for state, _hidden, _token, logical, _after in items:
            runner._physical_slot(state, logical)
        entries.extend(items)
        return True

    runner._run_append_entries = fake_append
    runner.on_normal_decode(
        [10, 20], [7, 8], torch.zeros(2, 1)
    )
    assert len(entries) == 2
    assert [s for s, *_ in entries] == [a, b]
    assert len(a.block_table) == 3 and a.ctx_len == 5
    assert len(b.block_table) == 3 and b.ctx_len == 5
    assert len(c.block_table) == 0 and c.ctx_len == 0


def test_mtp_append_chunks_large_batch_and_syncs_host_reuse(monkeypatch):
    from zipage.engine.spec_mtp import MtpRunner

    runner = MtpRunner.__new__(MtpRunner)
    runner.max_batch = 2
    chunks = []
    syncs = []
    runner._run_append_chunk = (
        lambda chunk: chunks.append(len(chunk)) or True
    )

    class Stream:
        def synchronize(self):
            syncs.append(1)

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: Stream()
    )
    assert runner._run_append_entries([1, 2, 3, 4, 5])
    assert chunks == [2, 2, 1]
    assert len(syncs) == 2


def test_mtp_dynamic_candidates_are_collected_round_robin():
    from zipage.engine.spec_mtp import MtpRunner

    runner = MtpRunner.__new__(MtpRunner)
    runner.candidate_mode = True
    runner.draft_vocab_size = 4
    runner.base_prefix = 0
    runner.dyn_capacity = 4
    runner.target_config = SimpleNamespace(speculative_draft_window=8)
    runner.vocab_size = 100
    runner._static_id_set = {0, 1, 2}
    runner._dyn_sig = None
    runner._host_dyn = torch.zeros(4, dtype=torch.int64)
    runner._draft_id_map = torch.zeros(4, dtype=torch.int64)
    runner._inv_dirty = False
    seq_a = SimpleNamespace(token_ids=[10, 11, 12, 13])
    seq_b = SimpleNamespace(token_ids=[20, 21, 22, 23])
    runner._update_draft_candidates([seq_a, seq_b], False)
    assert runner._host_dyn.tolist() == [13, 23, 12, 22]


def test_mtp_static_candidate_ids_skip_duplicate_cjk_tokens(monkeypatch):
    from zipage.engine.spec_mtp import MtpRunner

    class FakeTokenizer:
        def __len__(self):
            return 5

        def batch_decode(self, token_batches, skip_special_tokens=False):
            texts = ["x", "中", "x", "x", "文"]
            return [texts[item[0]] for item in token_batches]

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: FakeTokenizer(),
    )
    runner = MtpRunner.__new__(MtpRunner)
    runner.vocab_size = 5
    runner.model_path = "fake-tokenizer"
    ids = runner._build_static_candidate_ids(base=4, cjk_count=1)
    assert ids == [0, 1, 2, 4]
    assert len(ids) == len(set(ids))


def test_mtp_static_candidates_do_not_use_hardcoded_vocab_limit():
    from zipage.engine.spec_mtp import MtpRunner

    runner = MtpRunner.__new__(MtpRunner)
    runner.vocab_size = 250000
    ids = runner._build_static_candidate_ids(
        base=249000, cjk_count=0
    )
    assert len(ids) == 249000
    assert ids[-1] == 248999
    assert len(set(ids)) == 249000


def test_mtp_dynamic_candidate_scan_only_reads_new_tokens():
    from zipage.engine.spec_mtp import MtpRunner

    class CountingList(list):
        def __init__(self, values):
            super().__init__(values)
            self.slice_starts = []

        def __getitem__(self, item):
            if isinstance(item, slice):
                self.slice_starts.append(item.start)
            return super().__getitem__(item)

    runner = MtpRunner.__new__(MtpRunner)
    runner.candidate_mode = True
    runner.draft_vocab_size = 6
    runner.base_prefix = 0
    runner.dyn_capacity = 6
    runner.target_config = SimpleNamespace(speculative_draft_window=4)
    runner.vocab_size = 100
    runner._static_id_set = {0, 1, 2}
    runner._dyn_sig = None
    runner._host_dyn = torch.zeros(6, dtype=torch.int64)
    runner._draft_id_map = torch.zeros(6, dtype=torch.int64)
    runner._inv_dirty = False
    tokens = CountingList(range(10, 20))
    seq = SimpleNamespace(request_id=7, token_ids=tokens)
    runner._update_draft_candidates([seq], False)
    assert tokens.slice_starts[-1] == 6
    assert runner._host_dyn.tolist()[:4] == [19, 18, 17, 16]
    tokens.append(25)
    runner._update_draft_candidates([seq], False)
    assert tokens.slice_starts[-1] == 10
    assert runner._host_dyn.tolist()[:4] == [25, 19, 18, 17]
    runner._get_request_dynamic_window(seq, 4)
    assert tokens.slice_starts[-1] == 11


def test_mtp_overlong_prefill_keeps_tail_and_updates_position_offset():
    from collections import deque
    from zipage.engine.spec_mtp import MtpRunner, _MtpState

    runner = MtpRunner.__new__(MtpRunner)
    runner.block_size = 2
    runner.max_pages_width = 4
    runner.free_pages = deque([3, 4])
    runner.used_pages = {1, 2}
    runner.states = {}
    state = _MtpState(
        block_table=[1, 2],
        ctx_len=4,
        pos_offset=0,
        last_hidden=torch.zeros(2),
        valid=True,
    )
    tokens, hidden, count = runner._fit_prefill_pairs(
        state,
        list(range(10)),
        torch.arange(10, dtype=torch.float32),
    )
    assert count == 8
    assert tokens == list(range(2, 10))
    assert hidden.tolist() == list(range(2, 10))
    assert state.ctx_len == 0
    assert state.pos_offset == 6
    assert runner._ensure_pages(state, state.ctx_len + count)
    assert len(state.block_table) == 4


def test_model_runner_eager_fallback_updates_mtp_metadata():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner._in_warmup = False
    runner._last_prefill_meta = None
    runner._last_decode_meta = [(11, 7)]
    hidden = torch.ones(2, 3)
    logits = torch.zeros(2, 5)

    class Model:
        def __call__(self, input_ids, positions):
            return hidden

        def compute_logits(self, h):
            return logits

    runner.model = Model()
    calls = []
    runner.mtp_runner = SimpleNamespace(
        on_normal_decode=lambda ids, tokens, h: calls.append(
            (ids, tokens, h)
        )
    )
    out = runner._run_eager(
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        False,
    )
    assert out is logits
    assert calls == [([11], [7], hidden)]
    assert runner._last_decode_meta is None


def test_mtp_snapshot_trims_preallocated_pages_and_restores():
    from collections import deque
    from zipage.engine.spec_mtp import MtpRunner, _MtpState

    runner = MtpRunner.__new__(MtpRunner)
    runner.block_size = 4
    runner.max_pages_width = 4
    runner.num_pages = 8
    runner.hidden_size = 2
    runner.dtype = torch.float32
    runner.device = torch.device("cpu")
    runner.used_pages = {3, 4}
    runner.free_pages = deque([1, 2, 5, 6, 7])
    runner._state_tick = 0
    runner.k_cache = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    runner.v_cache = runner.k_cache.clone()
    state = _MtpState(
        block_table=[3, 4],
        ctx_len=4,
        pos_offset=0,
        last_hidden=torch.ones(2),
        valid=True,
    )
    runner.states = {7: state}
    runner._dyn_window_cache = {}
    snap = runner.snapshot_prefix_state(7)
    assert snap["k"].shape[0] == 1
    assert torch.equal(snap["k"][0], runner.k_cache[3])
    assert runner.restore_prefix_state(7, snap)
    restored = runner.states[7]
    assert restored.ctx_len == 4
    assert len(restored.block_table) == 1
    assert torch.equal(
        runner.k_cache[restored.block_table[0]], snap["k"][0]
    )


def test_dynamic_kv_budget_is_clamped_to_physical_pages():
    from zipage.engine.block_manager import BlockManager

    bm = BlockManager(
        8,
        256,
        max_blocks_per_seq=9,
        dynamic_ratio=0.5,
        min_cache_pages=4,
    )
    assert bm.max_pages_for(SimpleNamespace(num_tokens=4607)) == 8
    # 4608 tokens would compute to 9 logical pages, but only 8 exist.
    assert bm.max_pages_for(SimpleNamespace(num_tokens=4608)) == 8
    assert bm.max_pages_for(SimpleNamespace(num_tokens=100000)) == 8
    assert bm.max_pages_for(SimpleNamespace(num_tokens=100)) == 4
    bm.max_cache_pages = 5
    assert bm.max_pages_for(SimpleNamespace(num_tokens=100000)) == 5


def test_model_runner_uses_same_dynamic_page_budget():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.dynamic_cache_ratio = 0.5
    runner.block_size = 256
    runner.min_cache_pages = 4
    runner.max_blocks_per_seq = 9
    runner.config = SimpleNamespace(
        num_kvcache_blocks=8,
        max_cache_pages=0,
    )
    seq = SimpleNamespace(num_tokens=4608)
    assert runner.max_pages_for(seq) == 8
    runner.config.max_cache_pages = 5
    assert runner.max_pages_for(seq) == 5


def test_generate_rejects_mismatched_sampling_param_count_before_submit():
    from itertools import count

    engine = LLMEngine.__new__(LLMEngine)
    engine._request_counter = count()
    engine._condition = threading.Condition(threading.RLock())
    engine._serve_thread = None
    submitted = []
    engine.add_request = lambda *args, **kwargs: submitted.append(
        (args, kwargs)
    )
    with pytest.raises(ValueError, match="Expected 2 sampling"):
        engine.generate(
            ["a", "b"],
            [SamplingParams(temperature=1.0, max_tokens=4)],
            use_tqdm=False,
        )
    assert submitted == []


def test_generate_collects_only_its_batch_in_prompt_order():
    from itertools import count

    engine = LLMEngine.__new__(LLMEngine)
    engine._request_counter = count()
    engine._condition = threading.Condition(threading.RLock())
    engine._serve_thread = None
    engine.enable_async_compress = False
    engine.tokenizer = SimpleNamespace(
        decode=lambda tokens: ",".join(map(str, tokens))
    )
    engine.scheduler = SimpleNamespace(running=[], waiting=[])
    submitted = []

    def add_request(prompt, sp, request_id=None, stream=True):
        submitted.append((request_id, prompt, stream))

    engine.add_request = add_request
    engine._apply_pending_commands = lambda: None
    engine.reset_logger = lambda: None
    engine.log_step = lambda *args, **kwargs: None
    steps = iter(
        [
            [
                ("existing-0", [99], 0.1),
                ("0", [1, 2], 0.2),
            ],
            [
                ("1", [3], 0.3),
                ("existing-1", [98], 0.4),
            ],
        ]
    )
    engine.step = lambda: (next(steps), 1)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    result = engine.generate(
        ["p1", "p2"], [sp, sp], use_tqdm=False
    )
    assert submitted == [("0", "p1", False), ("1", "p2", False)]
    assert [item["token_ids"] for item in result] == [[1, 2], [3]]
    assert [item["text"] for item in result] == ["1,2", "3"]


def test_resolve_no_progress_evicts_idle_session_only_when_pages_exhausted():
    engine = LLMEngine.__new__(LLMEngine)
    calls = []
    engine.compress_future = None
    engine.scheduler = SimpleNamespace(
        is_finished=lambda: False,
        block_manager=SimpleNamespace(free_block_ids=[]),
    )
    engine._evict_idle_session = lambda: calls.append("evict") or True
    engine._apply_pending_commands = lambda: calls.append("apply")
    assert engine._resolve_no_progress() is True
    assert calls == ["evict", "apply"]

    calls.clear()
    engine.scheduler.block_manager.free_block_ids = [0]
    assert engine._resolve_no_progress() is False
    assert calls == []


def test_compression_layer_stride_must_be_positive():
    from zipage.config import CompressionConfig

    assert CompressionConfig(layer_stride=1).layer_stride == 1
    for bad in (0, -1):
        with pytest.raises(ValueError, match="layer_stride must be positive"):
            CompressionConfig(layer_stride=bad)


def test_global_score_history_pages_do_not_mark_newly_expanded_pages():
    from zipage.engine.model_runner import ModelRunner

    seq = SimpleNamespace(
        block_table=[10, 11, 12],
        score_block_table=[10, 11, 12],
        history_pages=1,
    )
    assert ModelRunner._history_score_block_table(seq) == [
        10,
        -11 - 2,
        -12 - 2,
    ]
    seq.history_pages = 2
    assert ModelRunner._history_score_block_table(seq) == [
        10,
        11,
        -12 - 2,
    ]


def test_compression_commit_updates_history_pages_and_expansion_does_not_reuse():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.model_runner import ModelRunner

    bm = BlockManager(8, 256)
    seq = SimpleNamespace(
        block_table=[0, 1],
        score_block_table=[0, 1],
        history_pages=0,
    )
    bm.commit_compression_score_table(seq)
    assert seq.history_pages == 1
    seq.block_table.append(2)
    seq.score_block_table.append(2)
    # Page 1 was written after compression; it must not be blended with the
    # pre-compression global score cache even though it is not the last page.
    assert ModelRunner._history_score_block_table(seq) == [0, -3, -4]


def test_deallocate_resets_global_score_history_pages():
    from collections import deque
    from zipage.engine.block_manager import BlockManager

    bm = BlockManager(4, 256)
    seq = SimpleNamespace(
        block_table=[0, 1],
        score_block_table=[0, 1],
        history_pages=1,
        num_cached_tokens=0,
        kv_len=0,
        prefill_pos=0,
        prefill_chunk_len=0,
        prefilled=True,
        committed_blocks=0,
        block_hashes=[],
    )
    bm.used_block_ids.update({0, 1})
    bm.free_block_ids = deque([2, 3])
    bm.blocks[0].ref_count = 1
    bm.blocks[1].ref_count = 1
    bm.deallocate(seq)
    assert seq.history_pages == 0


def test_mtp_kv_only_helper_does_not_call_full_decoder_layer(monkeypatch):
    from zipage.engine import spec_mtp
    from zipage.engine.spec_mtp import MtpRunner

    stored = []
    monkeypatch.setattr(
        spec_mtp,
        "partial_rotary",
        lambda k, cos, sin: k,
    )
    monkeypatch.setattr(
        spec_mtp,
        "store_kvcache",
        lambda k, v, k_cache, v_cache, slots: stored.append(
            (k, v, slots)
        ),
    )
    runner = MtpRunner.__new__(MtpRunner)
    runner.k_cache = object()
    runner.v_cache = object()
    runner.rotary = lambda positions, dtype: (
        torch.ones(positions.shape[0], 2),
        torch.zeros(positions.shape[0], 2),
    )
    attn = SimpleNamespace(
        num_heads=1,
        num_kv_heads=1,
        head_dim=4,
        qkv_proj=lambda h: torch.cat(
            [torch.zeros(h.shape[0], 8), h, h], dim=-1
        ),
        k_norm=lambda k: k,
    )
    # A non-callable layer would fail if the helper invoked the full decoder.
    runner.layer = SimpleNamespace(
        input_layernorm=lambda x: x,
        self_attn=attn,
    )
    x = torch.randn(3, 4)
    positions = torch.arange(3)
    slots = torch.tensor([1, 2, 3], dtype=torch.int32)
    runner._write_kv_from_mtp_input(x, positions, slots)
    assert len(stored) == 1
    k, v, used_slots = stored[0]
    assert k.shape == (3, 1, 4)
    assert v.shape == (3, 1, 4)
    assert torch.equal(used_slots, slots)


def test_prefix_restore_preserves_global_score_history_pages(monkeypatch):
    from zipage.engine.model_runner import ModelRunner

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner = ModelRunner.__new__(ModelRunner)
    runner.kv_cache = torch.zeros(2, 1, 2, 2, 1, 2)
    runner.attn_score_cache = torch.zeros(1, 2, 2, 1)
    runner.score_cache = None
    runner.mtp_runner = None
    runner._gdn_state_modules = lambda: []
    seq = SimpleNamespace(
        block_table=[0],
        score_block_table=[0],
        request_id=1,
        history_pages=0,
    )
    entry = {
        "prefix_len": 2,
        "kv_len": 2,
        "compressed": True,
        "history_pages": 1,
        "k": torch.zeros(1, 1, 2, 1, 2),
        "v": torch.zeros(1, 1, 2, 1, 2),
        "scores": torch.zeros(1, 1, 2, 1),
        "global_scores": None,
        "gdn": {},
        "mtp": None,
    }
    assert runner.restore_state_prefix(seq, entry)
    assert seq.history_pages == 1


def test_mtp_failed_page_allocation_releases_partial_pages():
    from collections import deque
    from zipage.engine.spec_mtp import MtpRunner

    runner = MtpRunner.__new__(MtpRunner)
    runner.block_size = 2
    runner.max_pages_width = 4
    runner.free_pages = deque([5])
    runner.used_pages = {1}
    state = SimpleNamespace(
        block_table=[1],
        ctx_len=2,
        pos_offset=0,
        valid=True,
        last_used=0,
    )
    runner.states = {"r": state}
    assert not runner._ensure_pages(
        state, 6, protected_ids={id(state)}
    )
    # The page allocated during the failed attempt must be rolled back.
    assert state.block_table == [1]
    assert runner.used_pages == {1}
    assert list(runner.free_pages) == [5]
    assert state.valid
    runner._invalidate_state(state)
    assert not state.valid
    assert state.block_table == []
    assert runner.used_pages == set()
    assert sorted(runner.free_pages) == [1, 5]


def test_dynamic_kv_planning_clamps_configured_max_to_capacity():
    from zipage.config import planning_dynamic_pages

    # 50 physical pages fit after reserving linear state.
    assert planning_dynamic_pages(1_000_000, 6000, 100, 1000) == 50
    assert planning_dynamic_pages(80, 6000, 100, 1000) == 50
    assert planning_dynamic_pages(20, 6000, 100, 1000) == 20
    assert planning_dynamic_pages(0, 6000, 100, 1000) == 0


def test_cpu_sampler_uses_fp64_exponential_without_tail_clamp(monkeypatch):
    from zipage.layers import sampler as sampler_module

    noise = torch.tensor([1.0, 4.0e-11], dtype=torch.float64)

    class FixedNoise:
        def exponential_(self, *args, **kwargs):
            return noise

    monkeypatch.setattr(
        sampler_module.torch,
        "empty_like",
        lambda *args, **kwargs: FixedNoise(),
    )
    probs = torch.tensor([[1.0, 5.0e-11]], dtype=torch.float32)
    # With the old clamp_min_(1e-10), token 1's score would be only 0.5.
    assert sampler_module._sample_probs_cpu(probs).item() == 1
