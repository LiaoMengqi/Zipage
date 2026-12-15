from __future__ import annotations

import queue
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

    def __init__(self, request_id: str, seq: "Sequence", engine=None):
        self.request_id = request_id
        self.seq = seq
        self.engine = engine
        self.finished = False
        self.finish_reason: str | None = None
        self.error: str | None = None
        self._queue: queue.Queue[StreamEvent] = queue.Queue()

    def put(self, event: StreamEvent):
        if event.finished:
            self.finished = True
            self.finish_reason = event.finish_reason
            self.error = event.error
        self._queue.put(event)

    def get(self, timeout: float | None = None) -> StreamEvent:
        if timeout is None:
            return self._queue.get()
        return self._queue.get(timeout=timeout)

    def __iter__(self) -> Iterator[StreamEvent]:
        while True:
            event = self.get()
            yield event
            if event.finished:
                break

    def abort(self, reason: str = "abort") -> bool:
        if self.engine is None:
            return False
        return self.engine.abort(self.request_id, reason=reason)
