from __future__ import annotations


class IncrementalDetokenizer:
    """Incrementally decode token ids into text for streaming responses.

    Supports skipping special tokens and stop strings with suffix holdback so
    a partial stop string is not emitted before it is resolved.
    """

    def __init__(
        self,
        tokenizer,
        skip_special_tokens: bool = True,
        stop_strings: list[str] | None = None,
        stop_token_ids: list[int] | None = None,
    ):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.stop_strings = [s for s in (stop_strings or []) if s]
        self.stop_token_ids = set(stop_token_ids or [])
        self.token_ids: list[int] = []
        self._decoded = ""
        self._hold = ""
        self.matched_stop: str | None = None
        # Re-base the decoded prefix periodically.  Between re-bases only the
        # short suffix is decoded, avoiding an O(N^2) full-history decode per
        # generated token while keeping a small decoding context window.
        self._decode_window = 64
        self._base_count = 0
        self._base_text = ""

    def _decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=self.skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def _rebase(self, full_text: str) -> None:
        """Pick a stable prefix boundary near the end of the token list."""
        n = len(self.token_ids)
        # Keep several tail tokens for tokenizers whose decode is sensitive to
        # local context; fall back to full decoding if no safe split exists.
        start = min(4, n)
        for back in range(start, min(n, start + 8) + 1):
            boundary = n - back
            prefix = self._decode(self.token_ids[:boundary]) if boundary else ""
            if prefix.endswith("\ufffd"):
                continue
            suffix = self._decode(self.token_ids[boundary:]) if boundary < n else ""
            if prefix + suffix == full_text:
                self._base_count = boundary
                self._base_text = prefix
                return
        self._base_count = 0
        self._base_text = ""

    def add_token(self, token_id: int) -> tuple[str, bool]:
        """Add one generated token; returns (text_delta, stop_hit)."""
        if token_id in self.stop_token_ids:
            return "", True
        self.token_ids.append(token_id)
        n = len(self.token_ids)
        if n - self._base_count >= self._decode_window:
            text = self._decode(self.token_ids)
            self._rebase(text)
        elif self._base_count:
            text = self._base_text + self._decode(
                self.token_ids[self._base_count :]
            )
        else:
            text = self._decode(self.token_ids)
        if text.startswith(self._decoded):
            delta = text[len(self._decoded) :]
        else:
            # Some tokenizers revise a trailing replacement character when the
            # rest of a UTF-8 sequence arrives; resynchronize on common prefix.
            n = min(len(text), len(self._decoded))
            i = 0
            while i < n and text[i] == self._decoded[i]:
                i += 1
            delta = text[i:]
        self._decoded = text
        if not delta:
            return "", False
        self._hold += delta
        return self._filter_stop_strings()

    def _filter_stop_strings(self) -> tuple[str, bool]:
        if not self.stop_strings:
            out, self._hold = self._hold, ""
            return out, False

        earliest = None
        matched = None
        for stop in self.stop_strings:
            pos = self._hold.find(stop)
            if pos != -1 and (earliest is None or pos < earliest):
                earliest = pos
                matched = stop
        if earliest is not None:
            out = self._hold[:earliest]
            self._hold = ""
            self.matched_stop = matched
            return out, True

        hold_len = 0
        max_len = max(len(s) for s in self.stop_strings)
        for k in range(1, min(max_len, len(self._hold)) + 1):
            suffix = self._hold[-k:]
            if any(stop.startswith(suffix) for stop in self.stop_strings):
                hold_len = k
        if hold_len:
            out = self._hold[:-hold_len]
            self._hold = self._hold[-hold_len:]
        else:
            out = self._hold
            self._hold = ""
        return out, False

    def finish(self) -> str:
        out, self._hold = self._hold, ""
        return out
