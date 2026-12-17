import atexit
from dataclasses import fields
import time
from time import perf_counter, sleep
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from zipage.config import Config
from zipage.sampling_params import SamplingParams
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.engine.scheduler import Scheduler
from zipage.engine.model_runner import ModelRunner
from zipage.engine.request import RequestHandle, StreamEvent

from collections import defaultdict, deque
from itertools import count


class LLMEngine:
    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        if kwargs.get("enable_log", False):
            config.profile_compression = True
        self.max_compress_blocks = config.max_compress_blocks
        self.ps = []
        self.events = []
        self.compress_events = []
        self.compress_done_events = []
        ctx = mp.get_context("spawn")
        port = kwargs.get("port", 2333)
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            compress_event = ctx.Event()
            compress_done_event = ctx.Event()
            process = ctx.Process(
                target=ModelRunner,
                args=(config, i, event, compress_event, compress_done_event, port),
            )
            process.start()
            self.ps.append(process)
            self.events.append(event)
            self.compress_events.append(compress_event)
            self.compress_done_events.append(compress_done_event)

        self.model_runner = ModelRunner(
            config,
            0,
            self.events,
            self.compress_events,
            self.compress_done_events,
            port,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        config.pad = self.tokenizer.pad_token_id
        self.scheduler = Scheduler(config)
        self.speculative_tokens = int(getattr(config, "speculative_tokens", 0))
        self.speculative_enabled = (
            self.speculative_tokens >= 2
            and config.tensor_parallel_size == 1
            and bool(getattr(self.model_runner, "_verify_graphs", None))
        )
        self._spec_serial_rr = 0
        self.spec_max_batch = max(
            1, int(getattr(self.model_runner, "spec_max_batch", 1) or 1)
        )
        self.spec_batch_enabled = (
            self.speculative_enabled
            and self.spec_max_batch > 1
            and getattr(self.model_runner, "mtp_runner", None) is not None
        )
        if self.speculative_enabled:
            batch_note = (
                f", batch up to {self.spec_max_batch}"
                if self.spec_batch_enabled
                else ""
            )
            print(
                f"[zipage] speculative decoding enabled: "
                f"up to {self.speculative_tokens} draft tokens/step"
                f"{batch_note}",
                flush=True,
            )

        self.enable_log = kwargs.get("enable_log", False)
        self.log_interval = kwargs.get("log_interval", 5)
        self.logger = defaultdict(list)
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.compress_future = None
        self.run_future = None
        self.enable_async_compress = config.enable_async_compress
        self.enable_hybrid_engine = config.enable_hybrid_engine

        # Add threading events for task completion
        self.compress_task_event = threading.Event()
        self.time_record = defaultdict(int)
        self._monitor_state = self._new_monitor_state()

        # Online serving state: commands are applied between engine steps.
        self._command_lock = threading.RLock()
        self._condition = threading.Condition(self._command_lock)
        self._pending_commands: deque = deque()
        self._request_handles: dict[str, RequestHandle] = {}
        self._seq_handles: dict[int, RequestHandle] = {}
        self._sessions: dict[str, Sequence] = {}
        self._session_active: dict[str, str | None] = {}
        self._request_counter = count()
        self._serve_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._serve_error: Exception | None = None

        atexit.register(self.exit)

    def exit(self):
        if getattr(self, "_exited", False):
            return
        self._exited = True
        self.stop()
        self.executor.shutdown(wait=True)
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
        request_id: str | None = None,
        stream: bool = True,
        session_id: str | None = None,
    ) -> RequestHandle | None:
        """Register an online request and return a streaming handle.

        If session_id is given, the request is a turn on a persistent session.
        Prompt tokens are appended as the new user turn's suffix and the
        compressed KV cache / recurrent state from previous turns is reused.
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if not prompt:
            raise ValueError("prompt must contain at least one token")
        if session_id is not None and not stream:
            raise ValueError("persistent session requests require stream=True")
        token_ids = list(prompt)
        if request_id is None:
            request_id = str(next(self._request_counter))
        with self._condition:
            if stream and request_id in self._request_handles:
                raise ValueError(f"duplicate request_id: {request_id}")
            if session_id is not None:
                if session_id in self._sessions:
                    seq = self._sessions[session_id]
                    if self._session_active.get(session_id) is not None:
                        raise ValueError(
                            f"session {session_id!r} already has an active request"
                        )
                    seq.time_arrived = time.time()
                    seq._metrics_recorded = False
                    handle = RequestHandle(request_id, seq, self)
                    self._request_handles[request_id] = handle
                    self._seq_handles[seq.request_id] = handle
                    self._session_active[session_id] = request_id
                    self._pending_commands.append(
                        ("add_turn", session_id, token_ids, sampling_params)
                    )
                    self._condition.notify_all()
                    return handle
                seq = Sequence(token_ids, sampling_params)
                seq.time_arrived = time.time()
                seq.session_id = session_id
                seq.persistent = True
                self._sessions[session_id] = seq
                self._session_active[session_id] = request_id
                handle = RequestHandle(request_id, seq, self)
                self._request_handles[request_id] = handle
                self._seq_handles[seq.request_id] = handle
                self._pending_commands.append(("add", seq))
                self._condition.notify_all()
                return handle
            seq = Sequence(token_ids, sampling_params)
            seq.time_arrived = time.time()
            handle = RequestHandle(request_id, seq, self) if stream else None
            if stream:
                self._request_handles[request_id] = handle
                self._seq_handles[seq.request_id] = handle
            self._pending_commands.append(("add", seq))
            self._condition.notify_all()
        return handle

    def abort(self, request_id: str, reason: str = "abort") -> bool:
        with self._condition:
            handle = self._request_handles.get(request_id)
            if handle is None or handle.finished:
                return False
            self._pending_commands.append(("abort", request_id, reason))
            self._condition.notify_all()
        return True

    def close_session(self, session_id: str, reason: str = "abort") -> bool:
        with self._condition:
            seq = self._sessions.pop(session_id, None)
            if seq is None:
                return False
            active_turn = self._session_active.pop(session_id, None)
            self._pending_commands.append(
                ("close_session", seq, active_turn, reason)
            )
            self._condition.notify_all()
        return True

    def _wait_compress_future(self):
        if self.compress_future is not None and not self.compress_future.done():
            self.compress_future.result()
            self.compress_future = None
            self.compress_task_event.clear()

    def _pop_handle(self, handle: RequestHandle):
        with self._condition:
            if self._request_handles.get(handle.request_id) is handle:
                del self._request_handles[handle.request_id]
            if self._seq_handles.get(handle.seq.request_id) is handle:
                del self._seq_handles[handle.seq.request_id]

    def _apply_pending_commands(self):
        with self._condition:
            commands = list(self._pending_commands)
            self._pending_commands.clear()
        for command in commands:
            if command[0] == "add":
                self.scheduler.add(command[1])
                continue
            if command[0] == "add_turn":
                _, session_id, token_ids, sampling_params = command
                seq = self._sessions.get(session_id)
                if seq is None:
                    continue
                seq.append_prompt_tokens(token_ids)
                seq.temperature = sampling_params.temperature
                seq.max_tokens = sampling_params.max_tokens
                seq.ignore_eos = sampling_params.ignore_eos
                seq.stop_token_ids = set(sampling_params.stop_token_ids or [])
                seq.status = SequenceStatus.WAITING
                self.scheduler.add(seq)
                continue
            if command[0] == "close_session":
                _, seq, active_turn, reason = command
                self._wait_compress_future()
                self.scheduler.release(seq)
                seq.status = SequenceStatus.FINISHED
                seq.finish_reason = reason
                if hasattr(self.model_runner, "free_request_states"):
                    self.model_runner.free_request_states([seq.request_id])
                if active_turn is not None:
                    if not getattr(seq, "_metrics_recorded", False):
                        if not getattr(seq, "time_finished", 0):
                            seq.time_finished = time.time()
                        self._record_finished_metrics(seq, active_turn)
                    with self._condition:
                        handle = self._request_handles.get(active_turn)
                    if handle is not None and not handle.finished:
                        handle.put(
                            StreamEvent(
                                request_id=active_turn,
                                token_ids=[],
                                finished=True,
                                finish_reason=reason,
                            )
                        )
                        self._pop_handle(handle)
                continue

            _, request_id, reason = command
            with self._condition:
                handle = self._request_handles.get(request_id)
            if handle is None or handle.finished:
                continue
            seq = handle.seq
            # Do not free KV blocks while a background compression may use them.
            self._wait_compress_future()
            if seq.session_id is not None:
                with self._condition:
                    self._sessions.pop(seq.session_id, None)
                    self._session_active.pop(seq.session_id, None)
                self.scheduler.release(seq)
                seq.status = SequenceStatus.FINISHED
                seq.finish_reason = reason
                if hasattr(self.model_runner, "free_request_states"):
                    self.model_runner.free_request_states([seq.request_id])
            elif not seq.is_finished:
                self.scheduler.abort(seq)
                if hasattr(self.model_runner, "free_request_states"):
                    self.model_runner.free_request_states([seq.request_id])
            if not getattr(seq, "_metrics_recorded", False):
                if not getattr(seq, "time_finished", 0):
                    seq.time_finished = time.time()
                self._record_finished_metrics(seq, request_id)
            handle.put(
                StreamEvent(
                    request_id=request_id,
                    token_ids=[],
                    finished=True,
                    finish_reason=reason,
                )
            )
            self._pop_handle(handle)

    def _dispatch_events(self, events: list[tuple[Sequence, int]]):
        if not events:
            return
        # Group tokens per sequence so a speculative step or batched step
        # wakes the consumer once per sequence instead of once per token.
        grouped: dict[Sequence, list[int]] = {}
        order: list[Sequence] = []
        for seq, token_id in events:
            if seq not in grouped:
                grouped[seq] = []
                order.append(seq)
            grouped[seq].append(token_id)
        with self._condition:
            items = [
                (seq, self._seq_handles.get(seq.request_id), grouped[seq])
                for seq in order
            ]
        for seq, handle, token_ids in items:
            if seq.is_finished:
                rid = handle.request_id if handle is not None else str(seq.request_id)
                self._record_finished_metrics(seq, rid)
            if handle is None or handle.finished:
                continue
            finished = seq.is_finished
            reason = seq.finish_reason if finished else None
            if finished and seq.session_id is not None:
                # Release the session for its next turn before waking the
                # consumer, so the caller can immediately add_request().
                with self._condition:
                    if self._session_active.get(seq.session_id) == handle.request_id:
                        self._session_active[seq.session_id] = None
            handle.put(
                StreamEvent(
                    request_id=handle.request_id,
                    token_ids=token_ids,
                    finished=finished,
                    finish_reason=reason,
                )
            )
            if finished:
                self._pop_handle(handle)

    def start(self):
        """Start the background online serving loop."""
        with self._condition:
            if self._serve_thread is not None and self._serve_thread.is_alive():
                return
            self._stop_event.clear()
            self._serve_thread = threading.Thread(
                target=self._serve_loop, name="zipage-serve", daemon=True
            )
            self._serve_thread.start()

    def stop(self):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        thread = self._serve_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=10)

    def _serve_loop(self):
        try:
            while not self._stop_event.is_set():
                with self._condition:
                    while not self._stop_event.is_set() and not (
                        self._pending_commands or not self.scheduler.is_finished()
                    ):
                        self._condition.wait(timeout=0.1)
                    if self._stop_event.is_set():
                        break
                if self.enable_async_compress:
                    outputs, num_tokens = self.async_step()
                else:
                    outputs, num_tokens = self.step()
                if not outputs and num_tokens == 0:
                    # No sequence made progress this step (e.g. memory
                    # pressure or a pending compression); yield instead of
                    # busy-spinning the scheduler loop.
                    sleep(0.001)
        except Exception as exc:
            self._serve_error = exc
            with self._condition:
                handles = list(self._request_handles.values())
                self._request_handles.clear()
                self._seq_handles.clear()
            for handle in handles:
                if not handle.finished:
                    handle.put(
                        StreamEvent(
                            request_id=handle.request_id,
                            token_ids=[],
                            finished=True,
                            finish_reason="error",
                            error=str(exc),
                        )
                    )

    def _compress_task(self, compress_seqs: list[Sequence]):
        start_time = perf_counter()
        self.model_runner.call("compress", compress_seqs)
        end_time = perf_counter()
        self.time_record["compress"] = end_time - start_time
        self.time_record["compress_sum"] += end_time - start_time
        self.scheduler.postprocess(compress_seqs)
        self.compress_task_event.clear()

    def _run_task(self, run_seqs: list[Sequence], is_prefill: bool):
        token_ids = self.model_runner.call("run", run_seqs, is_prefill)
        return self.scheduler.postprocess(run_seqs, token_ids)

    def _maybe_limit_spec_batch(
        self, seqs: list[Sequence], is_prefill: bool
    ) -> list[Sequence]:
        """Prefer one speculative sequence at a time when acceptance is high.

        With two concurrent decode streams, serializing speculative decode
        steps round-robin keeps the CUDA-graph verification shape (batch 1)
        and yields higher per-request and aggregate throughput than falling
        back to batched single-token decode.  Larger batches still favor
        standard batched decode, which amortizes weight reads across many
        sequences.
        """
        if (
            is_prefill
            or not self.speculative_enabled
            or getattr(self, "spec_batch_enabled", False)
            or len(seqs) <= 1
            or len(seqs) > 2
        ):
            return seqs
        calls = self.time_record.get("spec_calls", 0)
        tokens = self.time_record.get("spec_tokens", 0)
        if calls < 8:
            return seqs
        if tokens / calls < 3.0:
            return seqs
        idx = self._spec_serial_rr % len(seqs)
        self._spec_serial_rr += 1
        return [seqs[idx]]

    def _spec_decode_seqs(self, seqs: list[Sequence]):
        """Run one speculative decoding call on one or a batch of sequences.

        Returns ``(events, spec_count)`` or ``None`` if speculation is not
        available for this step.
        """
        if (
            not self.speculative_enabled
            or not seqs
            or self.model_runner.sampler.repetition_penalty_processor is not None
        ):
            return None
        if any(seq.require_compress for seq in seqs):
            return None
        if len(seqs) == 1:
            toks = self.model_runner.call(
                "spec_decode", seqs[0], self.speculative_tokens
            )
            if not toks:
                return None
            results = [toks]
        elif (
            getattr(self, "spec_batch_enabled", False)
            and len(seqs) <= self.spec_max_batch
        ):
            results = self.model_runner.call(
                "spec_decode_batch", seqs, self.speculative_tokens
            )
            if not results:
                return None
        else:
            return None
        events = []
        spec_count = 0
        for seq, toks in zip(seqs, results):
            if not toks:
                continue
            spec_count += len(toks)
            events.extend(self.scheduler.postprocess_spec(seq, toks))
        if not events:
            return None
        stats = getattr(self.model_runner, "_last_spec_stats", None) or {}
        self.time_record["spec_calls"] += 1
        self.time_record["spec_tokens"] += spec_count
        self.time_record["spec_draft"] += int(
            stats.get("draft", self.speculative_tokens)
        )
        self.time_record["spec_bonus"] += int(stats.get("bonus", 0))
        return events, spec_count

    def step(self):
        self._apply_pending_commands()
        if self.scheduler.is_finished():
            return [], 0
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            return [], 0
        compress_seqs: list[Sequence] = []
        for seq in seqs:
            if seq.require_compress:
                compress_seqs.append(seq)
        if compress_seqs:
            start_time = perf_counter()
            self.model_runner.call("compress", compress_seqs)
            self.scheduler.postprocess(compress_seqs)
            end_time = perf_counter()
            self.time_record["compress"] = end_time - start_time
            self.time_record["compress_sum"] += end_time - start_time
        self.time_record["compress_reqs"] = len(compress_seqs)
        seqs = self._maybe_limit_spec_batch(seqs, is_prefill)
        if not is_prefill:
            self.time_record["decode_reqs"] = len(seqs)
        start_time = perf_counter()
        events = None
        spec_count = 0
        if not is_prefill:
            spec_out = self._spec_decode_seqs(seqs)
            if spec_out is not None:
                events, spec_count = spec_out
        if events is None:
            token_ids = self.model_runner.call("run", seqs, is_prefill)
            events = self.scheduler.postprocess(seqs, token_ids)
        end_time = perf_counter()
        if is_prefill:
            self.time_record["prefill"] = end_time - start_time
            self.time_record["prefill_sum"] += end_time - start_time
        else:
            elapsed = end_time - start_time
            self.time_record["decode"] = elapsed / max(spec_count, 1)
            self.time_record["decode_step"] = elapsed
            self.time_record["decode_sum"] += elapsed
        outputs = [
            (
                seq.request_id,
                seq.completion_token_ids,
                seq.time_finished - seq.time_prefilled,
            )
            for seq in seqs
            if seq.is_finished and seq.session_id is None
        ]
        if outputs and hasattr(self.model_runner, "free_request_states"):
            self.model_runner.free_request_states([o[0] for o in outputs])
        self._dispatch_events(events)
        num_tokens = (
            sum(seq.prefill_chunk_len for seq in seqs)
            if is_prefill
            else -(spec_count if spec_count else len(seqs))
        )
        return outputs, num_tokens

    def async_step(self):
        self._apply_pending_commands()
        if self.scheduler.is_finished():
            return [], 0
        compress_task_completed = not self.compress_task_event.is_set()

        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            # A background compression may still be finishing.
            if self.compress_future is not None and not self.compress_future.done():
                self.compress_future.result()
                self.compress_future = None
                self.compress_task_event.clear()
            return [], 0
        compress_seqs: list[Sequence] = []
        run_seqs: list[Sequence] = []
        max_compress_blocks = 1
        if is_prefill:
            # Prefill chunks need the compressed KV before the same step's
            # forward, so run any required compression synchronously.
            for seq in seqs:
                if seq.require_compress:
                    compress_seqs.append(seq)
            if compress_seqs:
                if self.compress_future is not None:
                    self.compress_future.result()
                    self.compress_future = None
                    self.compress_task_event.clear()
                start_time = perf_counter()
                self.model_runner.call("compress", compress_seqs)
                end_time = perf_counter()
                self.time_record["compress"] = end_time - start_time
                self.time_record["compress_sum"] += end_time - start_time
                self.scheduler.postprocess(compress_seqs)
            run_seqs = seqs
            self.time_record["compress_reqs"] = len(compress_seqs)
        else:
            for seq in seqs:
                if seq.require_compress:
                    max_compress_blocks = max(max_compress_blocks, len(seq.block_table))
                    compress_seqs.append(seq)
                else:
                    run_seqs.append(seq)
            self.time_record["compress_reqs"] = len(compress_seqs)
            self.time_record["decode_reqs"] = len(run_seqs)

            if compress_seqs and compress_task_completed:
                self.compress_task_event.set()
                compress_concurrency = max(self.max_compress_blocks//max_compress_blocks, 1)
                self.compress_future = self.executor.submit(self._compress_task, compress_seqs[:compress_concurrency])

        if not is_prefill:
            run_seqs = self._maybe_limit_spec_batch(run_seqs, False)
        start_time = perf_counter()
        spec_events = None
        spec_count = 0
        if not is_prefill:
            spec_out = self._spec_decode_seqs(run_seqs)
            if spec_out is not None:
                spec_events, spec_count = spec_out
        if spec_events is not None:
            self.run_future = None
            events = spec_events
        else:
            self.run_future = (
                self.executor.submit(self._run_task, run_seqs, is_prefill)
                if run_seqs
                else None
            )
            events = self.run_future.result() if self.run_future is not None else []
        end_time = perf_counter()

        if is_prefill:
            self.time_record["prefill"] = end_time - start_time
            self.time_record["prefill_sum"] += end_time - start_time
        else:
            elapsed = end_time - start_time
            self.time_record["decode"] = elapsed / max(spec_count, 1)
            self.time_record["decode_step"] = elapsed
            self.time_record["decode_sum"] += elapsed

        outputs = [
            (
                seq.request_id,
                seq.completion_token_ids,
                seq.time_finished - seq.time_prefilled,
            )
            for seq in run_seqs
            if seq.is_finished and seq.session_id is None
        ]
        if outputs and hasattr(self.model_runner, "free_request_states"):
            self.model_runner.free_request_states([o[0] for o in outputs])
        self._dispatch_events(events)
        num_tokens = (
            sum(seq.prefill_chunk_len for seq in run_seqs)
            if is_prefill
            else -(spec_count if spec_count else len(run_seqs))
        )
        return outputs, num_tokens

    _TTFT_BUCKETS = (
        0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
    )
    _TPOT_BUCKETS = (
        0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0,
    )
    _DURATION_BUCKETS = (
        0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
    )

    def _new_monitor_state(self):
        return {
            "lock": threading.Lock(),
            "recent": deque(maxlen=200),
            "completed": 0,
            "ttft_count": 0,
            "ttft_sum": 0.0,
            "ttft_buckets": [0] * len(self._TTFT_BUCKETS),
            "tpot_count": 0,
            "tpot_sum": 0.0,
            "tpot_buckets": [0] * len(self._TPOT_BUCKETS),
            "duration_count": 0,
            "duration_sum": 0.0,
            "duration_buckets": [0] * len(self._DURATION_BUCKETS),
            "prompt_tokens": 0,
            "generation_tokens": 0,
        }

    def _metrics_state(self):
        state = getattr(self, "_monitor_state", None)
        if state is None:
            state = self._new_monitor_state()
            self._monitor_state = state
        return state

    def _record_finished_metrics(self, seq: Sequence, request_id: str):
        if getattr(seq, "_metrics_recorded", False):
            return
        seq._metrics_recorded = True
        arrival = float(getattr(seq, "time_arrived", 0.0) or 0.0)
        first = float(getattr(seq, "time_prefilled", 0.0) or 0.0)
        finish = float(getattr(seq, "time_finished", 0.0) or 0.0) or time.time()
        prompt_tokens = int(getattr(seq, "num_prompt_tokens", 0) or 0)
        output_tokens = int(getattr(seq, "num_completion_tokens", 0) or 0)
        ttft = (
            max(0.0, first - arrival)
            if arrival > 0.0 and first > 0.0
            else None
        )
        tpot = (
            max(0.0, finish - first) / max(output_tokens - 1, 1)
            if first > 0.0 and finish >= first and output_tokens >= 2
            else None
        )
        duration = (
            max(0.0, finish - arrival) if arrival > 0.0 else None
        )
        entry = {
            "request_id": request_id,
            "time": time.strftime("%H:%M:%S", time.localtime(finish)),
            "finished_at": finish,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "ttft_ms": round(ttft * 1000.0, 3) if ttft is not None else None,
            "tpot_ms": round(tpot * 1000.0, 3) if tpot is not None else None,
            "total_ms": round(duration * 1000.0, 3) if duration is not None else None,
            "finish_reason": getattr(seq, "finish_reason", None),
            "session_id": getattr(seq, "session_id", None),
        }
        state = self._metrics_state()
        with state["lock"]:
            state["recent"].append(entry)
            state["completed"] += 1
            state["prompt_tokens"] += prompt_tokens
            state["generation_tokens"] += output_tokens
            if ttft is not None:
                state["ttft_count"] += 1
                state["ttft_sum"] += ttft
                for i, bound in enumerate(self._TTFT_BUCKETS):
                    if ttft <= bound:
                        state["ttft_buckets"][i] += 1
            if tpot is not None:
                state["tpot_count"] += 1
                state["tpot_sum"] += tpot
                for i, bound in enumerate(self._TPOT_BUCKETS):
                    if tpot <= bound:
                        state["tpot_buckets"][i] += 1
            if duration is not None:
                state["duration_count"] += 1
                state["duration_sum"] += duration
                for i, bound in enumerate(self._DURATION_BUCKETS):
                    if duration <= bound:
                        state["duration_buckets"][i] += 1

    @staticmethod
    def _percentile(sorted_values: list[float], q: float):
        if not sorted_values:
            return None
        idx = min(
            len(sorted_values) - 1,
            max(0, int(round(q * (len(sorted_values) - 1)))),
        )
        return sorted_values[idx]

    def get_monitor_metrics(self) -> dict:
        state = self._metrics_state()
        with state["lock"]:
            recent = list(state["recent"])
            completed = state["completed"]
            ttft_count = state["ttft_count"]
            ttft_sum = state["ttft_sum"]
            ttft_buckets = list(state["ttft_buckets"])
            tpot_count = state["tpot_count"]
            tpot_sum = state["tpot_sum"]
            tpot_buckets = list(state["tpot_buckets"])
            duration_count = state["duration_count"]
            duration_sum = state["duration_sum"]
            duration_buckets = list(state["duration_buckets"])
            prompt_tokens = state["prompt_tokens"]
            generation_tokens = state["generation_tokens"]
        ttft_vals = sorted(
            e["ttft_ms"] for e in recent if e.get("ttft_ms") is not None
        )
        tpot_vals = sorted(
            e["tpot_ms"] for e in recent if e.get("tpot_ms") is not None
        )
        duration_vals = sorted(
            e["total_ms"] for e in recent if e.get("total_ms") is not None
        )
        return {
            "completed_requests": completed,
            "prompt_tokens_total": prompt_tokens,
            "generation_tokens_total": generation_tokens,
            "ttft": {
                "count": ttft_count,
                "sum_ms": round(ttft_sum * 1000.0, 3),
                "avg_ms": round(ttft_sum / ttft_count * 1000.0, 3)
                if ttft_count
                else None,
                "recent_p50_ms": round(pp, 3)
                if (pp := self._percentile(ttft_vals, 0.50)) is not None
                else None,
                "recent_p95_ms": round(pp, 3)
                if (pp := self._percentile(ttft_vals, 0.95)) is not None
                else None,
                "buckets": [
                    {"le": bound, "count": ttft_buckets[i]}
                    for i, bound in enumerate(self._TTFT_BUCKETS)
                ],
            },
            "tpot": {
                "count": tpot_count,
                "sum_ms": round(tpot_sum * 1000.0, 3),
                "avg_ms": round(tpot_sum / tpot_count * 1000.0, 3)
                if tpot_count
                else None,
                "recent_p50_ms": round(pp, 3)
                if (pp := self._percentile(tpot_vals, 0.50)) is not None
                else None,
                "recent_p95_ms": round(pp, 3)
                if (pp := self._percentile(tpot_vals, 0.95)) is not None
                else None,
                "buckets": [
                    {"le": bound, "count": tpot_buckets[i]}
                    for i, bound in enumerate(self._TPOT_BUCKETS)
                ],
            },
            "request_duration": {
                "count": duration_count,
                "sum_ms": round(duration_sum * 1000.0, 3),
                "avg_ms": round(duration_sum / duration_count * 1000.0, 3)
                if duration_count
                else None,
                "recent_p50_ms": round(pp, 3)
                if (pp := self._percentile(duration_vals, 0.50)) is not None
                else None,
                "recent_p95_ms": round(pp, 3)
                if (pp := self._percentile(duration_vals, 0.95)) is not None
                else None,
                "buckets": [
                    {"le": bound, "count": duration_buckets[i]}
                    for i, bound in enumerate(self._DURATION_BUCKETS)
                ],
            },
            "recent": recent,
        }

    def get_request_metrics(self, request_id: str):
        state = self._metrics_state()
        with state["lock"]:
            for entry in reversed(state["recent"]):
                if entry.get("request_id") == request_id:
                    return dict(entry)
        return None

    @staticmethod
    def live_request_timing(seq: Sequence):
        now = time.time()
        arrival = float(getattr(seq, "time_arrived", 0.0) or 0.0)
        first = float(getattr(seq, "time_prefilled", 0.0) or 0.0)
        output_tokens = int(getattr(seq, "num_completion_tokens", 0) or 0)
        ttft_ms = (
            round(max(0.0, first - arrival) * 1000.0, 3)
            if arrival > 0.0 and first > 0.0
            else None
        )
        elapsed_ms = (
            round(max(0.0, now - arrival) * 1000.0, 3)
            if arrival > 0.0
            else None
        )
        tpot_ms = (
            round(max(0.0, now - first) * 1000.0 / max(output_tokens - 1, 1), 3)
            if first > 0.0 and output_tokens >= 2
            else None
        )
        return {
            "time_arrived": arrival,
            "time_first_token": first,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "elapsed_ms": elapsed_ms,
        }

    def is_finished(self):
        with self._condition:
            return self.scheduler.is_finished() and not self._pending_commands

    def reset_logger(self):
        self.logger.clear()

    def _append_log_entry(
        self, time_from_start, running_seqs, waiting_seqs, decode_throughput
    ):
        self.logger["throughput"].append(decode_throughput)
        self.logger["running_seqs"].append(running_seqs)
        self.logger["waiting_seqs"].append(waiting_seqs)
        self.logger["block_occupancy"].append(
            self.scheduler.block_manager.block_occupancy
        )
        self.logger["compress_reqs"].append(
            self.time_record["compress_reqs"]
            if "compress_reqs" in self.time_record
            else 0
        )
        self.logger["decode_reqs"].append(
            self.time_record["decode_reqs"] if "decode_reqs" in self.time_record else 0
        )
        self.logger["time"].append(time_from_start)

        for key in ["decode", "compress"]:
            if (not key in self.logger) or (
                self.logger[key][-1] != self.time_record[key]
            ):
                self.logger[key].append(self.time_record[key])

        for key in self.model_runner.time_record:
            if not key.endswith("_sum"):
                if (not key in self.logger) or (
                    self.logger[key][-1] != self.model_runner.time_record[key]
                ):
                    self.logger[key].append(self.model_runner.time_record[key])

    def log_step(self, time_from_start, running_seqs, waiting_seqs, decode_throughput):
        if not self.enable_log:
            return
        should_log = ("time" not in self.logger) or time_from_start - self.logger[
            "time"
        ][-1] > self.log_interval
        if should_log:
            self._append_log_entry(
                time_from_start, running_seqs, waiting_seqs, decode_throughput
            )

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = (
            tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
            if use_tqdm else None
        )
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp, stream=False)
        self._apply_pending_commands()
        outputs = {}
        prefill_throughput = decode_throughput = 0.0
        start_time = perf_counter()
        self.reset_logger()
        dt = start_time
        while not self.is_finished():
            t = perf_counter()
            if self.enable_async_compress:
                output, num_tokens = self.async_step()
            else:
                output, num_tokens = self.step()
            current_time = perf_counter()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (current_time - t)
            else:
                decode_throughput = -num_tokens / (current_time - dt)
                dt = current_time
            if pbar is not None:
                pbar.set_postfix(
                    {
                        "Prefill": f"{int(prefill_throughput)}tok/s",
                        "Decode": f"{int(decode_throughput)}tok/s",
                    }
                )
            self.log_step(
                current_time - start_time,
                len(self.scheduler.running),
                len(self.scheduler.waiting),
                decode_throughput,
            )
            for request_id, token_ids, gen_time in output:
                outputs[request_id] = (token_ids, gen_time)
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[request_id] for request_id in sorted(outputs.keys())]
        outputs = [
            {
                "text": self.tokenizer.decode(token_ids),
                "token_ids": token_ids,
                "gen_time": gen_time,
            }
            for token_ids, gen_time in outputs
        ]
        if use_tqdm:
            pbar.close()
        return outputs
