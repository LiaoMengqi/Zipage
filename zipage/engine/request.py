from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator, TYPE_CHECKING

if TYPE_CHECKING:
    from zipage.engine.sequence import Sequence


@dataclass
class StreamEvent:
    request_id: str
    token_ids: list[int] = field(default_factory=list)
    finished: bool = False
    finish_reason: str | None = None
    error: str | None = None


class RequestHandle:
    """Handle returned by LLMEngine.add_request() for an online request."""

    def __init__(
        self,
        request_id: str,
        seq: "Sequence",
        engine=None,
        max_pending_events: int = 256,
        max_pending_tokens: int = 4096,
    ):
        self.request_id = request_id
        self.seq = seq
        self.engine = engine
        self.finished = False
        self.finish_reason: str | None = None
        self.error: str | None = None
        self._events: deque[StreamEvent] = deque()
        self._cond = threading.Condition(threading.Lock())
        self._pending_tokens = 0
        self._max_pending_events = max(1, int(max_pending_events))
        self._max_pending_tokens = max(1, int(max_pending_tokens))
        self._backpressure_abort_requested = False

    def put(self, event: StreamEvent) -> bool:
        engine = None
        with self._cond:
            if self.finished:
                return False
            if event.finished:
                self.finished = True
                self.finish_reason = event.finish_reason
                self.error = event.error
                self.engine = None
                self._events.append(event)
                self._pending_tokens += len(event.token_ids)
                self._cond.notify_all()
                return True
            if self._backpressure_abort_requested:
                return False
            tokens = len(event.token_ids)
            if (
                len(self._events) >= self._max_pending_events
                or self._pending_tokens + tokens > self._max_pending_tokens
            ):
                # Never block the shared serve thread on a slow consumer.
                # Stop accepting unsent tokens and ask the engine to cancel
                # this request; the terminal abort event can still enqueue.
                self._backpressure_abort_requested = True
                engine = self.engine
            else:
                self._events.append(event)
                self._pending_tokens += tokens
                self._cond.notify_all()
                return True
        abort_handle = getattr(engine, "abort_handle", None)
        if abort_handle is not None:
            abort_handle(self, reason="backpressure")
        return False

    def get(self, timeout: float | None = None) -> StreamEvent:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._events:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty
                    self._cond.wait(remaining)
            event = self._events.popleft()
            self._pending_tokens = max(
                0, self._pending_tokens - len(event.token_ids)
            )
            return event

    def __iter__(self) -> Iterator[StreamEvent]:
        while True:
            event = self.get()
            yield event
            if event.finished:
                break

    def abort(self, reason: str = "abort") -> bool:
        if self.engine is None or self.finished:
            return False
        abort_handle = getattr(self.engine, "abort_handle", None)
        if abort_handle is None:
            return False
        return abort_handle(self, reason=reason)
