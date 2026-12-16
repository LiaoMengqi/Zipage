from collections import deque

from zipage.config import Config
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.engine.block_manager import BlockManager
from typing import Optional
import time


class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            config.max_cache_blocks_per_seq + 1,
            config.enable_prefix_cache,
            dynamic_ratio=config.dynamic_cache_ratio,
            min_cache_pages=config.min_cache_pages,
        )
        self.enable_prefix_cache = config.enable_prefix_cache
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.free_query_ids: deque[int] = deque(range(config.max_concurrency))
        self.used_query_ids: set[int] = set()
        self.enable_hybrid_engine = config.enable_hybrid_engine
        self.query_cache_len = config.query_cache_len
        self.block_size = self.block_manager.block_size
        self.speculative_tokens = int(getattr(config, "speculative_tokens", 0) or 0)
        self._last_was_prefill = False

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def _allocate_query_id(self, seq: Sequence):
        query_id = self.free_query_ids.popleft()
        self.used_query_ids.add(query_id)
        seq.query_id = query_id

    def _deallocate_query_id(self, seq: Sequence):
        if seq.query_id != -1:
            self.used_query_ids.remove(seq.query_id)
            self.free_query_ids.append(seq.query_id)
            seq.query_id = -1

    def schedule(self) -> tuple[list[Sequence], bool]:
        # query slots allocation
        if (
            self.enable_hybrid_engine
            and self.running
            and any(seq.query_id == -1 for seq in self.running)
        ):
            running_seqs = []
            while self.running and len(self.free_query_ids) > 0:
                seq = self.running.popleft()
                running_seqs.append(seq)
                if seq.query_id == -1:
                    self._allocate_query_id(seq)
            self.running.extendleft(reversed(running_seqs))
        
        # prefill (chunked)
        prefilling_seqs = []
        num_batched_tokens = 0
        # When both prefill and decode work are pending, alternate between them
        # so a long chunked prefill does not starve running decode requests.
        allow_prefill = not (
            self.running and self.waiting and self._last_was_prefill
        )
        scheduled_ids = set()
        while allow_prefill and self.waiting and len(prefilling_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            if seq.request_id in scheduled_ids:
                # Only partially prefilled sequences remain; next step continues.
                break
            if seq.require_compress:
                # A previous compression is still pending; wait for the engine.
                break
            # Match prefix-cache blocks once when the request starts.
            if not seq.block_table and seq.kv_len == 0 and seq.prefill_pos == 0:
                self.block_manager.try_allocate_prefix(seq)

            total_len = len(seq)
            remaining = total_len - seq.prefill_pos
            if remaining <= 0:
                # Fully covered by prefix cache; rewind one token so we still
                # run a prefill step to produce logits for the next token.
                seq.prefill_pos -= 1
                seq.kv_len = min(seq.kv_len, seq.prefill_pos)
                remaining = 1
            max_pages = self.block_manager.max_pages_for(seq)
            page_capacity = max_pages * self.block_size

            if seq.query_id == -1 and len(self.free_query_ids) == 0:
                if not self.enable_hybrid_engine:
                    break
                if not self.can_decode_without_query_id(seq):
                    break

            budget = self.max_num_batched_tokens - num_batched_tokens
            if budget <= 0:
                break

            need_compress = False
            if seq.kv_len >= page_capacity:
                # Compression scoring needs the per-request query cache slot.
                # A hybrid no-query-id sequence cannot compress; wait for one.
                if seq.query_id == -1:
                    break
                # All max pages are full: compress before prefilling next chunk.
                if not self.block_manager.may_compress(seq):
                    break
                need_compress = True
                available_slots = page_capacity - (max_pages - 1) * self.block_size
            else:
                available_slots = page_capacity - seq.kv_len

            chunk_len = min(remaining, budget, available_slots)
            if chunk_len <= 0:
                break

            if not need_compress:
                allocatable = (
                    len(seq.block_table) + len(self.block_manager.free_block_ids)
                ) * self.block_size - seq.kv_len
                chunk_len = min(chunk_len, allocatable)
                if chunk_len <= 0:
                    break
                if not self.block_manager.ensure_prefill_blocks(
                    seq, seq.kv_len + chunk_len
                ):
                    break

            if seq.query_id == -1 and len(self.free_query_ids) > 0:
                self._allocate_query_id(seq)

            seq.prefill_chunk_len = chunk_len
            is_final = seq.prefill_pos + chunk_len >= total_len
            seq.status = SequenceStatus.RUNNING
            if is_final:
                self.waiting.popleft()
                self.running.append(seq)
            else:
                # Round-robin chunked prefill across waiting requests so one
                # long prompt does not monopolize all prefill steps.
                self.waiting.rotate(-1)
            scheduled_ids.add(seq.request_id)
            num_batched_tokens += chunk_len
            prefilling_seqs.append(seq)
        if prefilling_seqs:
            self._last_was_prefill = True
            return prefilling_seqs, True
        self._last_was_prefill = False

        # decode
        running_seqs = []
        decoding_and_compressing_seqs = []
        while self.running and len(decoding_and_compressing_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            rejoining_seqs = []
            if seq.query_id != -1:
                while not self.block_manager.can_append_or_compress(seq):
                    if self.running:
                        last_seq = self.running.pop()
                        if not last_seq.require_compress:
                            self.preempt(last_seq)
                        else:
                            rejoining_seqs.append(last_seq)
                    else:
                        # No other sequence available to preempt; suspend for
                        # this step (a pending compression may free memory).
                        running_seqs.append(seq)
                        break
                else:
                    self.block_manager.may_append(seq)
                    if self.speculative_tokens > 0:
                        # Pre-allocate the active page(s) needed to verify the
                        # next speculative batch so page boundaries do not
                        # truncate speculation early.
                        target = (
                            seq.kv_len + self.speculative_tokens + 1
                        )
                        limit_slots = (
                            self.block_manager.max_pages_for(seq)
                            * self.block_size
                        )
                        if target <= limit_slots:
                            self.block_manager.ensure_prefill_blocks(seq, target)
                    running_seqs.append(seq)
                    decoding_and_compressing_seqs.append(seq)
            else:
                not_blocking = self.can_decode_without_query_id(seq)
                while not_blocking and not self.block_manager.can_append(seq):
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        running_seqs.append(seq)
                        break
                else:
                    running_seqs.append(seq)
                    if not_blocking:
                        self.block_manager.may_append(seq)
                        decoding_and_compressing_seqs.append(seq)
            self.running.extend(reversed(rejoining_seqs))
        self.running.extendleft(reversed(running_seqs))
        return decoding_and_compressing_seqs, False

    def can_decode_without_query_id(self, seq: Sequence) -> bool:
        if seq.num_blocks < self.block_manager.max_pages_for(seq):
            return True
        else:
            return seq.last_block_num_tokens <= self.block_size - self.query_cache_len

    def can_allocate_query_id(self, seq: Sequence, is_prefill: bool) -> bool:
        return len(self.free_query_ids) > 0 and (
            len(seq.block_table) < self.block_manager.max_pages_for(seq)
            or seq.last_block_num_tokens <= self.block_size - self.query_cache_len + 1
        )

    def preempt(self, seq: Sequence):
        assert seq.require_compress == False
        seq.status = SequenceStatus.WAITING
        # Preemption restarts from the full token sequence; clear compressed
        # state so the re-prefill treats it as a fresh sequence.
        seq.compressed = False
        seq.compress_pages = 0
        seq.new_block_table = []
        seq.block_to_release = []
        self._deallocate_query_id(seq)
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def release(self, seq: Sequence):
        if seq.require_compress:
            self.block_manager.deallocate_block_to_release(seq)
            if seq.new_block_table:
                seq.block_table = seq.new_block_table
                seq.new_block_table = []
            seq.require_compress = False
        for queue in (self.waiting, self.running):
            try:
                queue.remove(seq)
            except ValueError:
                pass
        self.block_manager.deallocate(seq)
        self._deallocate_query_id(seq)

    def abort(self, seq: Sequence) -> bool:
        if seq.is_finished:
            return False
        self.release(seq)
        seq.finish_reason = seq.finish_reason or "abort"
        seq.status = SequenceStatus.FINISHED
        return True

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids: Optional[list[int]] = None,
    ) -> list[tuple[Sequence, int]]:
        events: list[tuple[Sequence, int]] = []
        for seq in seqs:
            if seq.require_compress:
                self.block_manager.deallocate_block_to_release(seq)
                seq.block_table = seq.new_block_table
                seq.new_block_table = []
                # Compression keeps block_size * (max_blocks_per_seq - 1)
                # tokens in the first blocks, leaving the last page active.
                seq.kv_len = (len(seq.block_table) - 1) * self.block_size
                seq.num_cached_tokens = seq.kv_len
                seq.block_hashes = [-1] * len(seq.block_table)
                seq.compressed = True
                seq.require_compress = False
            if token_ids is not None:
                token_id = token_ids.pop(0)
                if token_id is not None:
                    seq.append_token(token_id)
                    hit_eos = not seq.ignore_eos and token_id == self.eos
                    hit_stop = token_id in getattr(seq, "stop_token_ids", ())
                    hit_len = seq.num_completion_tokens == seq.max_tokens
                    if hit_eos or hit_stop or hit_len:
                        seq.finish_reason = (
                            "stop" if (hit_eos or hit_stop) else "length"
                        )
                        seq.time_finished = time.time()
                        seq.status = SequenceStatus.FINISHED
                        self.running.remove(seq)
                        if seq.session_id is None:
                            self.block_manager.deallocate(seq)
                            self._deallocate_query_id(seq)
                    events.append((seq, token_id))
        return events

    def postprocess_spec(
        self,
        seq: Sequence,
        token_ids: list[int],
    ) -> list[tuple[Sequence, int]]:
        """Append multiple verified tokens from one speculative decode step."""
        events: list[tuple[Sequence, int]] = []
        for token_id in token_ids:
            seq.append_token(token_id)
            hit_eos = not seq.ignore_eos and token_id == self.eos
            hit_stop = token_id in getattr(seq, "stop_token_ids", ())
            hit_len = seq.num_completion_tokens == seq.max_tokens
            if hit_eos or hit_stop or hit_len:
                seq.finish_reason = "stop" if (hit_eos or hit_stop) else "length"
                seq.time_finished = time.time()
                seq.status = SequenceStatus.FINISHED
                self.running.remove(seq)
                if seq.session_id is None:
                    self.block_manager.deallocate(seq)
                    self._deallocate_query_id(seq)
            events.append((seq, token_id))
            if seq.is_finished:
                break
        return events
