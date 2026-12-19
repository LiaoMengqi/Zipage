import argparse
import json
import threading
import time
from types import SimpleNamespace

import pytest

from zipage.cli import (
    TerminalStyle,
    build_parser,
    get_chat_stop_token_ids,
    render_user_turn,
    resolve_model_path,
    sanitize_text,
)
from zipage.engine.request import StreamEvent
from zipage.engine.scheduler import Scheduler
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.engine.zipage_engine import LLMEngine
from zipage.sampling_params import SamplingParams


def test_cli_parser_defaults():
    parser = build_parser()
    args = parser.parse_args(["Qwen3-0.6B"])
    assert args.model == "Qwen3-0.6B"
    assert args.kv_budget == 4864
    assert args.block_size == 256
    assert args.kv_ratio == pytest.approx(0.2)
    assert args.min_pages is None
    assert args.use_redundancy is True
    assert args.linear_redundancy is True
    assert args.lightning_redundancy is False
    assert args.redundancy_block_size == 0
    assert args.use_global_score is True
    assert args.decay_factor == pytest.approx(0.5)
    assert args.debug is False
    assert args.color == "auto"
    assert parser.parse_args(
        ["m", "--no-use-redundancy", "--no-lightning-redundancy", "--kv-ratio", "0"]
    ).use_redundancy is False


def test_sanitize_text_replaces_surrogates():
    assert "\ud800" not in sanitize_text("a\ud800b")
    assert sanitize_text("你好") == "你好"


def test_resolve_model_path(tmp_path, monkeypatch):
    model_dir = tmp_path / "MyModel"
    model_dir.mkdir()
    assert resolve_model_path(str(model_dir)) == str(model_dir)
    monkeypatch.setenv("ZIPAGE_MODEL_DIR", str(tmp_path))
    assert resolve_model_path("MyModel") == str(model_dir)
    with pytest.raises(FileNotFoundError):
        resolve_model_path("DoesNotExist")


class ChatTokenizer:
    bos_token = None
    bos_token_id = None
    chat_template = "{{ placeholder }}"

    def __init__(self):
        self.vocab = {"<|im_end|>": 5, "<|im_start|>": 6}

    def get_vocab(self):
        return dict(self.vocab)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "|".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_render_user_turn_chat_template_delta():
    tok = ChatTokenizer()
    first = render_user_turn(tok, "hi", True, "sys", True, True, 5)
    assert first == [ord(c) for c in "sys|hi"]
    second = render_user_turn(tok, "next", False, "sys", True, True, 5)
    assert second[0] == ord("\n")
    assert second[1:] == [ord(c) for c in "next"]
    # If previous turn did not end at a chat boundary, prepend end token.
    second2 = render_user_turn(tok, "next", False, "sys", True, False, 5)
    assert second2[:2] == [5, ord("\n")]


def test_get_chat_stop_token_ids():
    tok = ChatTokenizer()
    tok.eos_token_id = 5
    stop_ids, end_id = get_chat_stop_token_ids(tok)
    assert 5 in stop_ids and end_id == 5


def make_cpu_scheduler_config():
    return SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        eos=-999,
        num_kvcache_blocks=100,
        kvcache_block_size=4,
        max_cache_blocks_per_seq=3,
        enable_prefix_cache=False,
        dynamic_cache_ratio=0.2,
        min_cache_pages=2,
        max_concurrency=4,
        score_window_tokens=2,
    )


class FakeModelRunner:
    def __init__(self):
        self.freed = []

    def free_request_states(self, ids):
        self.freed.extend(ids)


@pytest.fixture
def bare_engine():
    eng = object.__new__(LLMEngine)
    eng.scheduler = Scheduler(make_cpu_scheduler_config())
    eng.model_runner = FakeModelRunner()
    eng.compress_future = None
    eng.compress_task_event = threading.Event()
    eng._command_lock = threading.RLock()
    eng._condition = threading.Condition(eng._command_lock)
    eng._pending_commands = __import__("collections").deque()
    eng._request_handles = {}
    eng._seq_handles = {}
    eng._sessions = {}
    eng._session_active = {}
    eng._request_counter = __import__("itertools").count()
    return eng


def test_online_add_abort_and_session_commands(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    handle = eng.add_request([1, 2, 3], sp, request_id="r1")
    assert handle is not None and handle.request_id == "r1"
    assert "r1" in eng._request_handles
    eng._apply_pending_commands()
    assert not eng.scheduler.is_finished()
    assert len(eng.scheduler.waiting) == 1
    assert eng.abort("r1", reason="test")
    eng._apply_pending_commands()
    event = handle.get(timeout=0.1)
    assert event.finished and event.finish_reason == "test" and event.token_ids == []
    assert eng.scheduler.is_finished()
    assert len(eng.scheduler.block_manager.used_block_ids) == 0
    assert eng.model_runner.freed == [handle.seq.request_id]
    assert "r1" not in eng._request_handles

    # Persistent session close removes session and releases sequence.
    sh = eng.add_request([1, 2, 3], sp, request_id="s1-t1", session_id="s1")
    eng._apply_pending_commands()
    assert "s1" in eng._sessions
    assert eng.close_session("s1") is True
    # session is removed immediately so a new request can reuse the id
    assert "s1" not in eng._sessions
    assert eng.add_request([7], sp, request_id="s1-new", session_id="s1")
    eng._apply_pending_commands()
    # old sequence was released and its handle got a terminal event
    ev = sh.get(timeout=0.1)
    assert ev.finished and ev.finish_reason == "abort"
    # new session is active and can be closed
    assert eng.close_session("s1")
    eng._apply_pending_commands()
    assert eng.scheduler.is_finished()


def test_generate_maps_batch_to_internal_sequence_ids(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    eng.enable_async_compress = False
    eng.tokenizer = SimpleNamespace(
        decode=lambda tokens: ",".join(map(str, tokens)),
        encode=lambda text: [1],
    )
    eng.reset_logger = lambda: None
    eng.log_step = lambda *args, **kwargs: None

    def fake_step():
        output = []
        for seq in list(eng.scheduler.waiting):
            eng.scheduler.waiting.remove(seq)
            seq.append_token(7)
            seq.status = SequenceStatus.FINISHED
            seq.time_finished = time.time()
            output.append((seq.request_id, seq.completion_token_ids[:], 0.1))
        return output, 1

    eng.step = fake_step
    results = eng.generate(["a", "b"], [sp, sp], use_tqdm=False)
    assert [item["token_ids"] for item in results] == [[7], [7]]


def test_finished_handle_cannot_abort_recreated_request(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    old = eng.add_request([1], sp, request_id="same")
    eng._apply_pending_commands()
    assert eng.abort("same")
    eng._apply_pending_commands()
    old_event = old.get(timeout=0.1)
    assert old_event.finished and old.engine is None

    new = eng.add_request([2], sp, request_id="same")
    eng._apply_pending_commands()
    assert old.abort() is False
    eng._apply_pending_commands()
    assert not new.finished
    assert new.seq in eng.scheduler.waiting


def test_abort_after_compression_failure_has_single_terminal_event(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    handle = eng.add_request([1], sp, request_id="r")
    eng._apply_pending_commands()
    assert eng.abort("r")

    def fail_compression():
        handle.seq.status = SequenceStatus.FINISHED
        handle.seq.finish_reason = "error"
        handle.put(
            StreamEvent(
                request_id="r",
                token_ids=[],
                finished=True,
                finish_reason="error",
                error="compression failed: test",
            )
        )

    eng._wait_compress_future = fail_compression
    eng._apply_pending_commands()
    event = handle.get(timeout=0.1)
    assert event.finished and event.finish_reason == "error"
    assert event.error == "compression failed: test"
    with pytest.raises(Exception):
        handle.get(timeout=0.01)
    assert handle.finish_reason == "error"
    assert handle.error == "compression failed: test"


def test_add_turn_command_does_not_cross_session_recreation(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    old_first = eng.add_request(
        [11], sp, request_id="t1", session_id="s"
    )
    eng._apply_pending_commands()
    # Simulate turn 1 finishing and making the session idle.
    eng._session_active["s"] = None
    old_first.finished = True
    eng._pop_handle(old_first)

    old_turn = eng.add_request(
        [22], sp, request_id="turn", session_id="s"
    )
    assert eng.close_session("s")
    new = eng.add_request(
        [33], sp, request_id="new", session_id="s"
    )
    eng._apply_pending_commands()
    assert new.seq.token_ids == [33]
    assert list(eng.scheduler.waiting).count(new.seq) == 1
    assert eng._sessions["s"] is new.seq
    # The old turn handle got its terminal event from close_session, and its
    # pending add_turn did not append to the replacement sequence.
    ev = old_turn.get(timeout=0.1)
    assert ev.finished and ev.finish_reason == "abort"


def test_old_abort_does_not_remove_recreated_session(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    old = eng.add_request(
        [1], sp, request_id="old", session_id="s"
    )
    eng._apply_pending_commands()
    assert eng.abort("old")
    assert eng.close_session("s")
    new = eng.add_request(
        [33], sp, request_id="new", session_id="s"
    )
    eng._apply_pending_commands()
    assert eng._sessions.get("s") is new.seq
    assert eng._session_active.get("s") == "new"
    assert list(eng.scheduler.waiting).count(new.seq) == 1
    assert not new.finished and not new.seq.is_finished


def test_old_abort_command_does_not_cancel_reused_request_id(bare_engine):
    eng = bare_engine
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    old = eng.add_request([1], sp, request_id="A")
    eng._apply_pending_commands()
    assert eng.abort("A")
    # Old request completes normally before the queued abort is consumed.
    eng.scheduler.waiting.remove(old.seq)
    old.seq.status = SequenceStatus.FINISHED
    old.finished = True
    eng._pop_handle(old)

    new = eng.add_request([44], sp, request_id="A")
    eng._apply_pending_commands()
    assert not new.finished and not new.seq.is_finished
    assert list(eng.scheduler.waiting).count(new.seq) == 1
    assert eng._request_handles.get("A") is new


def test_abort_session_cleans_lru_and_notifies_eviction(bare_engine):
    eng = bare_engine
    evicted = []
    eng._session_evict_callbacks = [evicted.append]
    sp = SamplingParams(temperature=1.0, max_tokens=4)
    handle = eng.add_request(
        [1, 2], sp, request_id="r", session_id="s"
    )
    eng._apply_pending_commands()
    assert "s" in eng._session_last_used
    assert eng.abort("r")
    eng._apply_pending_commands()
    assert "s" not in eng._sessions
    assert "s" not in eng._session_active
    assert "s" not in eng._session_last_used
    assert evicted == ["s"]
    assert handle.get(timeout=0.1).finished
