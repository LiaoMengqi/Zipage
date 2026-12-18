import threading
from collections import OrderedDict, defaultdict
from types import SimpleNamespace

from zipage.engine.block_manager import BlockPrefixIndex
from zipage.engine.memory_manager import MemoryManager
from zipage.engine.model_runner import ModelRunner
from zipage.engine.spec_mtp import MtpRunner
from zipage.engine.zipage_engine import LLMEngine
from zipage.engine.sequence import Sequence
from zipage.sampling_params import SamplingParams


def test_block_prefix_index_uses_chained_block_hashes():
    index = BlockPrefixIndex(block_size=4, max_prompts=4, window_tokens=1024)
    assert index.common_prefix_tokens([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 0
    index.add([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    # Two full blocks match; trailing tokens are ignored at block granularity.
    assert index.common_prefix_tokens([1, 2, 3, 4, 5, 6, 7, 8, 11, 12]) == 8
    # Only the first block matches (the block hash chain breaks after it).
    assert index.common_prefix_tokens([1, 2, 3, 4, 99, 99, 99, 99]) == 4
    assert index.common_prefix_tokens([8, 8, 8, 8]) == 0


def test_block_prefix_index_bounds_window_prompt_count_and_supports_clear():
    index = BlockPrefixIndex(block_size=4, max_prompts=2, window_tokens=8)
    index.add([1, 2, 3, 4, 5, 6, 7, 8])
    index.add([8, 8, 8, 8, 8, 8, 8, 8])
    index.add([9, 9, 9, 9, 9, 9, 9, 9])
    # Only the last two prompts remain; the window keeps two full blocks.
    assert index.common_prefix_tokens([9, 9, 9, 9, 9, 9, 9, 9, 9]) == 8
    assert index.common_prefix_tokens([1, 2, 3, 4]) == 0
    index.clear()
    assert index.common_prefix_tokens([9, 9, 9, 9]) == 0


def test_engine_assigns_auto_prefix_boundary_from_shared_prefix():
    engine = LLMEngine.__new__(LLMEngine)
    engine.model_runner = SimpleNamespace(
        config=SimpleNamespace(is_hybrid=True, enable_prefix_cache=True)
    )
    engine._block_prefix_index = BlockPrefixIndex(
        block_size=4, max_prompts=4, window_tokens=1024
    )
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    first = Sequence(list(range(10)), sp)
    engine._assign_auto_prefix_boundary(first)
    assert first.prefix_cache_len == 0
    second = Sequence(list(range(8)) + [99, 98], sp)
    engine._assign_auto_prefix_boundary(second)
    assert second.prefix_cache_len == 8
    assert second._prefix_cache_pending is True
    third = Sequence([0, 1, 2, 3, 4, 77], sp)
    engine._assign_auto_prefix_boundary(third)
    assert third.prefix_cache_len == 4


def test_engine_probes_cached_block_hash_even_without_recent_prompt_chain():
    """Cached snapshots stay reachable after the prompt index forgets them."""
    index = BlockPrefixIndex(block_size=4, max_prompts=4, window_tokens=1024)
    first_block = [0, 1, 2, 3]
    second_block = [4, 5, 6, 7]
    tokens = first_block + second_block
    chain = index.chain_hashes(tokens)
    runner = ModelRunner.__new__(ModelRunner)
    runner.is_hybrid = True
    runner.memory_manager = MemoryManager(
        cpu_budget_bytes=1024 * 1024, gpu_transient_budget_bytes=0
    )
    assert runner.memory_manager.put(
        chain[1], {"prefix_len": 8, "k": None}, 0
    )
    runner.config = SimpleNamespace(is_hybrid=True, enable_prefix_cache=True)
    engine = LLMEngine.__new__(LLMEngine)
    engine.model_runner = runner
    # Deliberately empty: the original prompt has been evicted from the index.
    engine._block_prefix_index = BlockPrefixIndex(
        block_size=4, max_prompts=4, window_tokens=1024
    )
    seq = Sequence(tokens + [99, 98], SamplingParams(temperature=1.0, max_tokens=4))
    engine._assign_auto_prefix_boundary(seq)
    assert seq.prefix_cache_len == 8
    assert seq._prefix_cache_key == chain[1]


def test_full_attention_compressed_boundary_requires_exceeding_page_capacity():
    engine = LLMEngine.__new__(LLMEngine)
    engine.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            is_hybrid=False,
            enable_prefix_cache=True,
            enable_compressed_prefix_cache=True,
        )
    )
    engine._block_prefix_index = BlockPrefixIndex(
        block_size=4, max_prompts=4, window_tokens=1024
    )
    engine.scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(max_pages_for=lambda seq: 2)
    )
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    first = Sequence(list(range(16)), sp)
    engine._assign_auto_prefix_boundary(first)
    short = Sequence(list(range(8)) + [99, 98], sp)
    engine._assign_auto_prefix_boundary(short)
    assert short.prefix_cache_len == 0
    long = Sequence(list(range(12)) + [77], sp)
    engine._assign_auto_prefix_boundary(long)
    assert long.prefix_cache_len == 12
    assert long._prefix_cache_pending is True


def test_state_restore_sets_compressed_before_block_allocation():
    engine = LLMEngine.__new__(LLMEngine)
    entry = {"prefix_len": 12, "kv_len": 8, "compressed": True}
    engine.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            is_hybrid=False,
            enable_prefix_cache=True,
            enable_compressed_prefix_cache=True,
        ),
        lookup_state_prefix=lambda hashes, budget=None: entry,
        restore_state_prefix=lambda seq, e: calls.append(("restore", seq.compressed)) or True,
    )
    engine._block_prefix_index = BlockPrefixIndex(
        block_size=4, max_prompts=4, window_tokens=1024
    )
    calls = []
    engine.scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(
            ensure_prefill_blocks=lambda seq, kv_len: calls.append(
                ("ensure", seq.compressed)
            )
            or True,
            deallocate=lambda seq: calls.append(("deallocate", seq.compressed)),
        )
    )
    engine.time_record = defaultdict(int)
    seq = Sequence(list(range(16)), SamplingParams(temperature=1.0, max_tokens=4))
    seq.prefix_cache_len = 12
    seq._prefix_block_hashes = [1, 2, 3]
    assert engine._try_restore_state_prefix(seq) is True
    assert calls[0] == ("ensure", True)
    assert calls[1] == ("restore", True)
    assert seq.compressed is True
    assert seq.prefill_pos == 12 and seq.kv_len == 8


def _runner_with_entries(tokens, lengths):
    runner = ModelRunner.__new__(ModelRunner)
    runner.is_hybrid = True
    runner.memory_manager = MemoryManager(
        cpu_budget_bytes=1024 * 1024, gpu_transient_budget_bytes=0
    )
    index = BlockPrefixIndex(block_size=4, window_tokens=1024)
    chain = index.chain_hashes(tokens)
    for plen in lengths:
        key = chain[plen // 4 - 1]
        assert runner.memory_manager.put(
            key, {"prefix_len": plen, "k": None}, 0
        )
    return runner


def test_lookup_state_prefix_by_block_hash_chain_picks_longest_match():
    first = list(range(4))
    second = list(range(100, 104))
    third = list(range(200, 204))
    runner = _runner_with_entries(first + second + third, [4, 8, 12])
    index = BlockPrefixIndex(block_size=4, window_tokens=1024)
    chosen = runner.lookup_state_prefix(
        index.chain_hashes(first + second + third)
    )
    assert chosen["prefix_len"] == 12
    # A differing later block falls back to the longest matching boundary.
    chosen = runner.lookup_state_prefix(
        index.chain_hashes(first + second + [999, 999, 999, 999])
    )
    assert chosen["prefix_len"] == 8
    chosen = runner.lookup_state_prefix(
        index.chain_hashes(first + [777, 777, 777, 777])
    )
    assert chosen["prefix_len"] == 4
    assert runner.lookup_state_prefix(
        index.chain_hashes([999, 999, 999, 999])
    ) is None


class _FakeHFTokenizer:
    def __init__(self, length=100):
        self.length = length

    def __len__(self):
        return self.length

    def batch_decode(self, ids, skip_special_tokens=False):
        out = []
        for item in ids:
            i = item[0]
            # Token ids 50..53 represent CJK tokens; the rest are ASCII-ish.
            out.append("中" if 50 <= i < 54 else "x")
        return out


def test_build_static_candidate_ids_plain_prefix():
    runner = MtpRunner.__new__(MtpRunner)
    runner.vocab_size = 100
    runner.model_path = "unused"
    ids = runner._build_static_candidate_ids(base=8, cjk_count=0)
    assert ids == list(range(8))


def test_build_static_candidate_ids_reserves_cjk_slots(monkeypatch):
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: _FakeHFTokenizer()),
    )
    runner = MtpRunner.__new__(MtpRunner)
    runner.vocab_size = 100
    runner.model_path = "unused"
    ids = runner._build_static_candidate_ids(base=8, cjk_count=3)
    assert ids == [0, 1, 2, 3, 4, 50, 51, 52]
    assert len(ids) == len(set(ids)) == 8


def test_monitor_metrics_track_actual_prefill_vs_reused_tokens():
    engine = LLMEngine.__new__(LLMEngine)
    engine._monitor_state = engine._new_monitor_state()
    seq = SimpleNamespace(
        num_prompt_tokens=100,
        num_completion_tokens=4,
        _turn_prefill_tokens=40,
        time_arrived=1.0,
        time_prefilled=1.5,
        time_finished=2.0,
        finish_reason="stop",
        session_id=None,
        _metrics_recorded=False,
    )
    engine._record_finished_metrics(seq, "req-1")
    metrics = engine.get_monitor_metrics()
    assert metrics["prompt_tokens_total"] == 100
    assert metrics["prefill_tokens_total"] == 40
    assert metrics["reused_prompt_tokens_total"] == 60
    assert metrics["recent"][0]["prefill_tokens"] == 40
    assert metrics["recent"][0]["reused_prompt_tokens"] == 60


def test_scheduler_shares_kv_prefix_but_uses_private_score_slots():
    """Shared KV pages must use separate per-request attention-score slots."""
    from zipage.engine.scheduler import Scheduler
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    cfg = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=12,
        eos=-999,
        num_kvcache_blocks=100,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=2,
        enable_prefix_cache=True,
        dynamic_cache_ratio=0.0,
        min_cache_pages=3,
        max_concurrency=16,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    tokens = list(range(20))
    first = Sequence(tokens, SamplingParams(temperature=1.0, max_tokens=2))
    sch.add(first)
    batch, is_prefill = sch.schedule()
    assert is_prefill and first.prefill_chunk_len == 12
    for seq in batch:
        seq.prefill_pos += seq.prefill_chunk_len
        seq.kv_len += seq.prefill_chunk_len
        seq.num_cached_tokens = seq.kv_len
    sch.postprocess(batch, [None] * len(batch))

    second = Sequence(tokens, SamplingParams(temperature=1.0, max_tokens=2))
    sch.add(second)
    # This test exercises block sharing without letting the active partial
    # first request win the scheduler's continuation priority.
    sch.waiting.remove(first)
    batch, is_prefill = sch.schedule()
    assert is_prefill and second in batch
    assert len(second.block_table) == 3
    assert second.prefill_chunk_len == 4
    bm = sch.block_manager
    assert bm.enable_prefix_cache is True
    assert second.block_table[:2] == first.block_table[:2]
    assert all(bm.blocks[bid].ref_count > 1 for bid in second.block_table[:2])
    assert bm.blocks[second.block_table[-1]].ref_count == 1
    # Score slots for the shared KV blocks are fresh sidecar slots; the
    # private tail block can use its own physical block id.
    assert second.score_block_table[:2] != first.score_block_table[:2]
    assert all(
        slot >= bm.num_kvcache_blocks for slot in second.score_block_table[:2]
    )
    assert second.score_block_table[-1] == second.block_table[-1]
    assert first.score_block_table == first.block_table
    # Compressing the shared-prefix request releases its sidecar score slots
    # and gives the private target blocks ordinary physical score slots.
    free_score_before = len(bm.free_score_block_ids)
    assert bm.may_compress(second)
    assert second.require_compress and len(second.new_block_table) == 3
    bm.deallocate_block_to_release(second)
    second.block_table = second.new_block_table
    second.new_block_table = []
    bm.commit_compression_score_table(second)
    assert second.score_block_table == second.block_table
    assert len(bm.free_score_block_ids) == free_score_before + 2


def test_block_manager_releases_and_reuses_shared_prefix_score_slots():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        sp = SamplingParams(temperature=1.0, max_tokens=4)
        bm = BlockManager(
            num_blocks=8,
            block_size=4,
            max_blocks_per_seq=3,
            enable_prefix_cache=True,
            num_score_blocks=11,
        )
        a = Sequence(list(range(8)), sp)
        assert bm.ensure_prefill_blocks(a, 8)
        a.prefill_pos = 8
        a.kv_len = 8
        a.num_cached_tokens = 8
        bm.commit_prefix_hashes(a)
        b = Sequence(list(range(20)), sp)
        bm.try_allocate_prefix(b)
        assert b.block_table == a.block_table[:2]
        assert len(b.score_block_table) == 2
        used_extra = set(b.score_block_table)
        assert used_extra <= set(range(8, 11))
        assert bm.ensure_prefill_blocks(b, 12)
        assert b.score_block_table[-1] == b.block_table[-1]
        assert len(b.score_block_table) == len(b.block_table) == 3

        bm.deallocate(b)
        assert b.score_block_table == [] and b.block_table == []
        assert used_extra <= set(bm.free_score_block_ids)
        assert a.score_block_table == a.block_table
        assert all(bm.blocks[bid].ref_count == 1 for bid in a.block_table)

        # Re-sharing reuses released sidecar slots rather than growing a pool.
        c = Sequence(list(range(20)), sp)
        bm.try_allocate_prefix(c)
        assert len(c.score_block_table) == 2
        assert set(c.score_block_table) <= set(range(8, 11))
        assert not (set(c.score_block_table) & set(a.score_block_table))

        # With no extra score slots, sharing is skipped entirely (safe fallback).
        bm2 = BlockManager(
            num_blocks=8,
            block_size=4,
            max_blocks_per_seq=3,
            enable_prefix_cache=True,
            num_score_blocks=8,
        )
        a2 = Sequence(list(range(8)), sp)
        assert bm2.ensure_prefill_blocks(a2, 8)
        a2.kv_len = 8
        bm2.commit_prefix_hashes(a2)
        b2 = Sequence(list(range(20)), sp)
        bm2.try_allocate_prefix(b2)
        assert b2.block_table == [] and b2.score_block_table == []
        assert b2.prefill_pos == 0 and b2.kv_len == 0
    finally:
        Sequence.block_size = old_block_size


def test_prefix_hash_is_published_only_after_kv_block_is_computed():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        sp = SamplingParams(temperature=1.0, max_tokens=4)
        bm = BlockManager(
            num_blocks=8,
            block_size=4,
            max_blocks_per_seq=3,
            enable_prefix_cache=True,
            num_score_blocks=11,
        )
        first = Sequence(list(range(8)), sp)
        # Only two of the first block's four tokens are scheduled; the full
        # CPU prompt exists, but its GPU KV page is not complete yet.
        assert bm.ensure_prefill_blocks(first, 2)
        assert bm.hash_to_block_id == {}
        first.kv_len = 2
        bm.commit_prefix_hashes(first)
        assert bm.hash_to_block_id == {}
        second = Sequence(list(range(8)), sp)
        bm.try_allocate_prefix(second)
        assert second.block_table == [] and second.prefill_pos == 0

        # Even after scheduling to the block boundary, publication waits for
        # the forward pass's postprocess commit.
        assert bm.ensure_prefill_blocks(first, 4)
        assert bm.hash_to_block_id == {}
        first.kv_len = 4
        bm.commit_prefix_hashes(first)
        assert bm.hash_to_block_id
        third = Sequence(list(range(8)), sp)
        bm.try_allocate_prefix(third)
        assert third.block_table == first.block_table[:1]
        assert third.prefill_pos == 4 and third.kv_len == 4
    finally:
        Sequence.block_size = old_block_size


def test_prefix_hash_commit_uses_incremental_cursor():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        sp = SamplingParams(temperature=1.0, max_tokens=4)
        bm = BlockManager(
            num_blocks=8,
            block_size=4,
            max_blocks_per_seq=8,
            enable_prefix_cache=True,
            num_score_blocks=8,
        )
        seq = Sequence(list(range(20)), sp)
        assert bm.ensure_prefill_blocks(seq, 20)
        seq.kv_len = 20
        calls = []
        original = bm._register_block_hash

        def tracked(s, idx):
            calls.append(idx)
            return original(s, idx)

        bm._register_block_hash = tracked
        bm.commit_prefix_hashes(seq)
        assert seq.committed_blocks == 5
        assert calls == [0, 1, 2, 3, 4]
        calls.clear()

        # One newly completed block should inspect only that block.
        for token in (100, 101, 102, 103):
            seq.append_token(token)
        assert bm.ensure_prefill_blocks(seq, 24)
        seq.kv_len = 24
        bm.commit_prefix_hashes(seq)
        assert seq.committed_blocks == 6
        assert calls == [5]

        # Session sequences are excluded before the cursor scan.
        calls.clear()
        seq.session_id = "persistent-session"
        seq.committed_blocks = 0
        bm.commit_prefix_hashes(seq)
        assert calls == []

        bm.deallocate(seq)
        assert seq.committed_blocks == 0
    finally:
        Sequence.block_size = old_block_size


def test_ensure_prefill_blocks_is_atomic_when_memory_is_short():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        sp = SamplingParams(temperature=1.0, max_tokens=4)
        bm = BlockManager(
            num_blocks=3,
            block_size=4,
            max_blocks_per_seq=3,
            enable_prefix_cache=False,
        )
        a = Sequence(list(range(8)), sp)
        assert bm.ensure_prefill_blocks(a, 8)
        assert len(bm.free_block_ids) == 1
        b = Sequence(list(range(8)), sp)
        assert not bm.ensure_prefill_blocks(b, 8)
        assert b.block_table == [] and b.score_block_table == []
        assert b.block_hashes == []
        assert len(bm.free_block_ids) == 1

        c = Sequence(list(range(8)), sp)
        assert bm.ensure_prefill_blocks(c, 4)
        assert len(c.block_table) == 1
        assert not bm.ensure_prefill_blocks(c, 8)
        assert len(c.block_table) == 1 and len(c.score_block_table) == 1
        assert bm.blocks[c.block_table[0]].ref_count == 1
    finally:
        Sequence.block_size = old_block_size


def test_prefix_restore_hook_runs_only_for_admitted_request():
    from zipage.engine.scheduler import Scheduler
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    cfg = SimpleNamespace(
        max_num_seqs=1,
        max_concurrency=1,
        max_num_batched_tokens=16,
        eos=-999,
        num_kvcache_blocks=8,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=4,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.0,
        min_cache_pages=2,
        score_window_tokens=2,
    )
    sch = Scheduler(cfg)
    admitted = []
    sch.prefix_restore_hook = lambda seq: admitted.append(seq)
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    first = Sequence([1, 2, 3, 4], sp)
    second = Sequence([5, 6, 7, 8], sp)
    sch.add(first)
    sch.add(second)
    batch, is_prefill = sch.schedule()
    assert is_prefill and batch == [first]
    # The second request is still waiting for admission; its prefix state has
    # not been restored and no GPU pages were reserved for it.
    assert admitted == [first]
    assert second in sch.waiting and not second.block_table


def test_snapshot_reservation_failure_does_not_release_other_budget():
    import math
    import threading
    import torch
    from zipage.engine.model_runner import ModelRunner

    class FakeMM:
        def __init__(self):
            self.reserved = []
            self.released = []
            self.puts = []

        def contains(self, key):
            return False

        def reserve_gpu(self, nbytes):
            self.reserved.append(nbytes)
            return False

        def release_gpu(self, nbytes):
            self.released.append(nbytes)

        def put(self, key, entry, nbytes):
            self.puts.append((key, nbytes))
            return True

    runner = ModelRunner.__new__(ModelRunner)
    runner.is_hybrid = True
    runner.block_size = 4
    runner.memory_manager = FakeMM()
    runner.kv_cache = torch.zeros(2, 2, 4, 4, 2, 3)
    runner.attn_score_cache = torch.zeros(2, 8, 4, 2)
    runner.score_cache = None
    runner._state_prefix_lock = threading.Lock()
    runner._prefix_cache_epoch = 0
    runner._state_prefix_pending = set()
    seq = Sequence(
        list(range(8)), SamplingParams(temperature=1.0, max_tokens=4)
    )
    seq.kv_len = 8
    seq.block_table = [0, 1]
    seq.score_block_table = [0, 1]
    assert not runner.capture_state_prefix(seq, 8, key=(123, 2))
    assert len(runner.memory_manager.reserved) == 1
    assert runner.memory_manager.released == []

    def page_bytes(tensor, count):
        return (
            tensor.shape[0]
            * count
            * math.prod(tensor.shape[2:])
            * tensor.element_size()
        )

    expected = (
        page_bytes(runner.kv_cache[0], 2)
        + page_bytes(runner.kv_cache[1], 2)
        + page_bytes(runner.attn_score_cache, 2)
    )
    assert runner.memory_manager.reserved == [expected]
    assert runner._state_prefix_pending == set()


def test_old_snapshot_epoch_does_not_publish_or_discard_new_pending():
    import threading
    from zipage.engine.model_runner import ModelRunner

    class FakeMM:
        def __init__(self):
            self.puts = []
            self.released = []

        def put(self, key, entry, nbytes):
            self.puts.append((key, nbytes))
            return True

        def release_gpu(self, nbytes):
            self.released.append(nbytes)

    runner = ModelRunner.__new__(ModelRunner)
    runner._state_prefix_lock = threading.Lock()
    runner._prefix_cache_epoch = 1
    runner._state_prefix_pending = {("old", 2)}
    runner.memory_manager = FakeMM()
    runner._finish_state_prefix_capture(
        ("old", 2), {}, staging_bytes=30, epoch=0
    )
    assert runner.memory_manager.puts == []
    assert runner.memory_manager.released == [30]
    # The same key may already be a new-epoch pending task; the old worker
    # must not remove it.
    assert ("old", 2) in runner._state_prefix_pending


def test_state_prefix_lookup_is_budget_qualified():
    from zipage.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.memory_manager = MemoryManager(
        cpu_budget_bytes=1024 * 1024, gpu_transient_budget_bytes=0
    )
    entry2 = {"prefix_len": 4, "budget": 2}
    entry4 = {"prefix_len": 4, "budget": 4}
    assert runner.memory_manager.put((123, 2), entry2, 0)
    assert runner.memory_manager.put((123, 4), entry4, 0)
    assert runner.lookup_state_prefix([123], 2) is entry2
    assert runner.lookup_state_prefix([123], 4) is entry4
    assert runner.lookup_state_prefix([123], 3) is None


def test_reused_page_cannot_match_stale_parent_hash():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        sp = SamplingParams(temperature=1.0, max_tokens=4)
        a_tokens = [1, 2, 3, 4]
        b_tokens = [5, 6, 7, 8]
        c_tokens = [9, 10, 11, 12]
        bm = BlockManager(
            num_blocks=3,
            block_size=4,
            max_blocks_per_seq=3,
            enable_prefix_cache=True,
            num_score_blocks=6,
        )
        first = Sequence(a_tokens + c_tokens, sp)
        assert bm.ensure_prefill_blocks(first, 8)
        first.kv_len = 8
        bm.commit_prefix_hashes(first)
        block_a, block_c = first.block_table
        hash_a, hash_ac = first.block_hashes
        assert bm.hash_to_block_id[hash_a] == block_a
        assert bm.hash_to_block_id[hash_ac] == block_c
        bm.deallocate(first)

        # Reuse block_c for C in a different context B -> C.  Reallocation
        # must invalidate the old A -> C hash mapping for that physical page.
        second = Sequence(b_tokens + c_tokens, sp)
        assert bm.ensure_prefill_blocks(second, 8)
        assert second.block_table[1] == block_c
        second.kv_len = 8
        bm.commit_prefix_hashes(second)
        assert hash_ac not in bm.hash_to_block_id

        # Even if a stale mapping is present (e.g. a duplicate registration),
        # lookup must validate the complete chained hash, not only the current
        # page's token ids.
        bm.hash_to_block_id[hash_ac] = block_c
        third = Sequence(a_tokens + c_tokens, sp)
        bm.try_allocate_prefix(third)
        assert third.block_table == [block_a]
        assert third.prefill_pos == 4 and third.kv_len == 4
        assert bm.hash_to_block_id[hash_a] == block_a
    finally:
        Sequence.block_size = old_block_size


def test_compression_handles_non_contiguous_shared_pages():
    from zipage.engine.block_manager import BlockManager
    from zipage.engine.sequence import Sequence
    from zipage.sampling_params import SamplingParams

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        sp = SamplingParams(temperature=1.0, max_tokens=4)
        common_first = [1, 2, 3, 4]
        a_tokens = common_first + [10, 11, 12, 13, 14, 15, 16, 17]
        # B's second block is partial, so B only publishes the first-block
        # hash while A publishes both first and second-block hashes.
        b_tokens = common_first + [99]
        c_tokens = common_first + [10, 11, 12, 13, 77]
        bm = BlockManager(
            num_blocks=12,
            block_size=4,
            max_blocks_per_seq=3,
            enable_prefix_cache=True,
            num_score_blocks=18,
        )
        a = Sequence(a_tokens, sp)
        assert bm.ensure_prefill_blocks(a, 12)
        a.kv_len = 12
        bm.commit_prefix_hashes(a)
        assert a.block_table == [0, 1, 2]

        b = Sequence(b_tokens, sp)
        assert bm.ensure_prefill_blocks(b, 8)
        b.kv_len = 5
        bm.commit_prefix_hashes(b)
        assert b.block_table == [3, 4]

        c = Sequence(c_tokens, sp)
        bm.try_allocate_prefix(c)
        # C composes its logical prefix from B's first page and A's second
        # page.  Physical sharing is therefore not a contiguous prefix in A.
        assert c.block_table == [3, 1]
        assert all(slot >= 12 for slot in c.score_block_table)
        assert [bm.blocks[bid].ref_count for bid in a.block_table] == [1, 2, 1]

        assert bm.may_compress(a)
        assert a.new_block_table[0] == 0
        assert a.new_block_table[1] != 1
        assert a.new_block_table[2] == 2
        assert a.block_to_release == [1]

        bm.deallocate_block_to_release(a)
        a.block_table = a.new_block_table
        a.new_block_table = []
        bm.commit_compression_score_table(a)
        bm.deallocate(c)
        # C must not release a page still referenced by A's compressed table.
        assert not (set(a.block_table) & set(bm.free_block_ids))
        assert all(bm.blocks[bid].ref_count > 0 for bid in a.block_table)
    finally:
        Sequence.block_size = old_block_size
