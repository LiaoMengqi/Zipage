from copy import copy
from enum import Enum, auto
from itertools import count
from typing import List, Optional
from zipage.sampling_params import SamplingParams
import time

class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params=SamplingParams()):
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.request_id = next(Sequence.counter)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        # Logical KV cache state:
        # kv_len: number of KV entries currently stored (after compression).
        # prefill_pos: number of original sequence tokens whose queries have
        #   been prefilled (may exceed kv_len after compression).
        self.kv_len = 0
        self.prefill_pos = 0
        self.prefill_chunk_len = 0
        self.num_cached_tokens = 0
        self.block_table = []
        # Logical block -> score-cache slot.  KV blocks may be shared by the
        # prefix cache while each request keeps private attention-score slots.
        self.score_block_table = []
        # Number of leading score pages that carry global-score history from
        # before the most recent compression. Pages at/after this index were
        # newly written since then and must not be blended with old cache data.
        self.history_pages = 0
        self.block_hashes = []
        # Incremental cursor: blocks below this index already attempted their
        # prefix-hash publication (or were supplied by a prefix-cache hit).
        self.committed_blocks = 0
        self.new_block_table = []
        self.block_to_release = []
        self.require_compress = False
        self.compressed = False
        self.compress_pages = 0
        self.prefilled = False
        self.time_arrived = time.time()
        self.time_prefilled=0
        self.time_finished=0
        self._metrics_recorded = False
        self.prefix_hit_tokens = 0
        self._recompute_tokens = 0
        self._recompute_counted_prefill = 0
        self.finish_reason: str | None = None
        self.session_id: str | None = None
        self.persistent = False
        # Optional hybrid prefix-cache boundary (token count) for a new
        # conversation. 0 disables prefix-state caching for this sequence.
        self.prefix_cache_len = 0
        self._prefix_cache_pending = False
        self._prefix_restore_attempted = False
        # Tokens for just the next prefill chunk, populated only in the
        # worker-side serialized copy (never the full prompt).
        self.input_tokens = []
        # Actual prefill query tokens processed in the current turn.  Kept
        # separate from num_prompt_tokens because session reuse/cached
        # prefixes mean the full prompt is not recomputed every turn.
        self._turn_prefill_tokens = 0
        self.prefix_hit_tokens = 0
        self._recompute_tokens = 0
        self._recompute_counted_prefill = 0
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.stop_token_ids = set(sampling_params.stop_token_ids or [])
        self.priority = int(getattr(sampling_params, "priority", 0) or 0)

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def last_n_completion_tokens(self, n: int):
        if n <= 0:
            return []
        start = max(self.num_prompt_tokens, self.num_tokens - n)
        return self.token_ids[start:]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
        self.prefilled = True
        if self.num_completion_tokens==1:
            self.time_prefilled=time.time()

    def append_prompt_tokens(self, token_ids: list[int]):
        """Append a new user turn's tokens to a persistent session sequence."""
        self.token_ids.extend(token_ids)
        self.num_tokens += len(token_ids)
        self.num_prompt_tokens = self.num_tokens
        self.prefilled = False
        self.finish_reason = None
        self.time_prefilled = 0
        self.time_finished = 0
        self._metrics_recorded = False
        self.prefix_cache_len = 0
        self._prefix_cache_pending = False
        self._turn_prefill_tokens = 0
        self.committed_blocks = 0

    def __getstate__(self):
        # Keep the full sequence contract (request_id, score slots, mixed
        # decode flag, session/temperature state, ...) in sync automatically.
        # A prefilled worker sequence cannot be re-prefilled from full tokens;
        # mixed-decode uses last_token explicitly in ModelRunner.
        state = self.__dict__.copy()
        if self.prefilled:
            state["token_ids"] = None
            state["input_tokens"] = (
                [self.last_token]
                if getattr(self, "_mixed_decode", False)
                else []
            )
        else:
            start = int(self.prefill_pos)
            chunk = int(self.prefill_chunk_len)
            end = start + chunk if chunk > 0 else len(self.token_ids)
            state["token_ids"] = None
            state["input_tokens"] = list(self.token_ids[start:end])
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.token_ids is None:
            # Worker-side prefilled sequences intentionally omit the prompt
            # token list to avoid shipping it over shared memory every step.
            self.token_ids = []
        if not hasattr(self, "input_tokens"):
            self.input_tokens = []
