from collections import deque

from zipage.config import Config
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.engine.block_manager import BlockManager
from typing import Optional
import time


class Scheduler:
    def __init__(self, config: Config):
        max_seqs = int(config.max_num_seqs)
        max_concurrency = int(getattr(config, "max_concurrency", -1) or -1)
        if max_concurrency > 0:
            max_seqs = min(max_seqs, max_concurrency)
        self.max_num_seqs = max(1, max_seqs)
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            config.max_cache_blocks_per_seq + 1,
            config.enable_prefix_cache
            and not getattr(config, "is_hybrid", False),
            dynamic_ratio=config.dynamic_cache_ratio,
            min_cache_pages=config.min_cache_pages,
        )
        self.enable_prefix_cache = config.enable_prefix_cache
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.block_size = self.block_manager.block_size
        Sequence.block_size = self.block_size
        self.speculative_tokens = int(getattr(config, "speculative_tokens", 0) or 0)
        self._last_was_prefill = False
        self.cache_aware_waiting = bool(
            getattr(config, "cache_aware_waiting", True)
        )
        self.cache_aware_window = max(
            1, int(getattr(config, "cache_aware_window", 8) or 8)
        )
        self.priority_preemption_threshold = max(
            0, int(getattr(config, "priority_preemption_threshold", 0) or 0)
        )
        self.max_preemptions_per_request = max(
            0, int(getattr(config, "max_preemptions_per_request", 0) or 0)
        )
        self.preempt_count = 0
        self.enable_mixed_chunk = bool(
            getattr(config, "enable_mixed_chunk", False)
        )
        self.last_mixed_decode_count = 0

    def is_finished(self):
        return not self.waiting and not self.running

    def reset(self):
        """Drop queued/running work and return the block pool to its initial state."""
        self.waiting.clear()
        self.running.clear()
        self._last_was_prefill = False
        self.block_manager.reset()
        self.preempt_count = 0

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    @staticmethod
    def _is_active_waiting(seq: Sequence) -> bool:
        return bool(seq.block_table or seq.prefill_pos > 0 or seq.kv_len > 0)

    @staticmethod
    def _priority(seq) -> int:
        return int(getattr(seq, "priority", 0) or 0)

    def _cache_affinity(self, seq: Sequence) -> int:
        return max(
            int(getattr(seq, "num_cached_tokens", 0) or 0),
            int(getattr(seq, "prefix_cache_len", 0) or 0),
        )

    def _pick_waiting_for_prefill(
        self, scheduled_ids: set, active_count: int
    ) -> tuple[int, bool] | None:
        """Pick a waiting request; active partial prefills are never windowed out."""
        best_idx = None
        best_is_new = True
        best_score = None
        # Already-active partial prefills can have been rotated behind new
        # requests.  Scan the whole waiting queue for them so a bounded
        # cache-aware window can never starve an in-progress prefill.
        for idx, candidate in enumerate(self.waiting):
            if (
                candidate.request_id in scheduled_ids
                or candidate.require_compress
                or not self._is_active_waiting(candidate)
            ):
                continue
            score = (
                self._priority(candidate),
                1,
                self._cache_affinity(candidate),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx
                best_is_new = False
        scan_limit = (
            self.cache_aware_window if self.cache_aware_waiting else 1
        )
        for idx in range(min(scan_limit, len(self.waiting))):
            candidate = self.waiting[idx]
            if (
                candidate.request_id in scheduled_ids
                or candidate.require_compress
            ):
                continue
            if self._is_active_waiting(candidate):
                continue
            if active_count >= self.max_num_seqs:
                continue
            score = (
                self._priority(candidate),
                0,
                self._cache_affinity(candidate),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx
                best_is_new = True
        if best_idx is None:
            return None
        return best_idx, best_is_new

    def _decode_page_reserve(self) -> int:
        """Pages kept free so every running decode covers its next step."""
        reserve = 0
        horizon = max(1, int(getattr(self, "speculative_tokens", 0) or 0) + 1)
        for seq in self.running:
            if seq.require_compress:
                continue
            available_slots = (
                len(seq.block_table) * self.block_size - seq.kv_len
            )
            if (
                available_slots < horizon
                and len(seq.block_table)
                < self.block_manager.max_pages_for(seq)
            ):
                reserve += 1
        return reserve

    def _select_preemption_victim(self, current) -> int | None:
        """Pick the lowest-priority (then youngest) preemptible running seq."""
        current_priority = self._priority(current)
        best_idx = None
        best_key = None
        for idx, candidate in enumerate(self.running):
            if candidate.require_compress:
                continue
            priority = self._priority(candidate)
            if (
                priority
                > current_priority + self.priority_preemption_threshold
            ):
                continue
            if (
                self.max_preemptions_per_request
                and int(getattr(candidate, "preemptions", 0) or 0)
                >= self.max_preemptions_per_request
            ):
                continue
            key = (priority, -idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        return best_idx

    def _preempt_for_priority_waiting(self, active_count: int) -> int:
        """Admit higher-priority waiting work by evicting lower-priority running."""
        while active_count >= self.max_num_seqs:
            candidate = None
            for seq in self.waiting:
                if self._is_active_waiting(seq) or seq.require_compress:
                    continue
                if candidate is None or self._priority(seq) > self._priority(candidate):
                    candidate = seq
            if candidate is None:
                break
            candidate_priority = self._priority(candidate)
            victim_idx = None
            victim_key = None
            for idx, seq in enumerate(self.running):
                if seq.require_compress:
                    continue
                priority = self._priority(seq)
                if (
                    priority + self.priority_preemption_threshold
                    >= candidate_priority
                ):
                    continue
                if (
                    self.max_preemptions_per_request
                    and int(getattr(seq, "preemptions", 0) or 0)
                    >= self.max_preemptions_per_request
                ):
                    continue
                key = (priority, -idx)
                if victim_key is None or key < victim_key:
                    victim_key = key
                    victim_idx = idx
            if victim_idx is None:
                break
            victim = self.running[victim_idx]
            del self.running[victim_idx]
            self.preempt(victim)
            active_count -= 1
        return active_count

    def schedule(self) -> tuple[list[Sequence], bool]:
        self.last_mixed_decode_count = 0
        # prefill (chunked)
        prefilling_seqs = []
        num_batched_tokens = 0
        # When both prefill and decode work are pending, alternate between them
        # so a long chunked prefill does not starve running decode requests.
        allow_prefill = not (
            self.running and self.waiting and self._last_was_prefill
        )
        scheduled_ids = set()
        skipped_ids = set()
        # max_num_seqs bounds all simultaneously active sequences: decoding
        # sequences, partially prefilled waiting sequences, and newly started
        # prefills.  Counting only the current prefill batch allowed the
        # running queue to grow past the limit and starve later decodes.
        active_count = len(self.running) + sum(
            1
            for seq in self.waiting
            if seq.block_table or seq.prefill_pos > 0 or seq.kv_len > 0
        )
        if allow_prefill and active_count >= self.max_num_seqs:
            active_count = self._preempt_for_priority_waiting(active_count)
        while allow_prefill and self.waiting and len(prefilling_seqs) < self.max_num_seqs:
            picked = self._pick_waiting_for_prefill(
                scheduled_ids | skipped_ids, active_count
            )
            if picked is None:
                break
            seq_index, is_new = picked
            seq = self.waiting[seq_index]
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
            decode_reserve = self._decode_page_reserve()

            budget = self.max_num_batched_tokens - num_batched_tokens
            if self.enable_mixed_chunk and self.running:
                prefilling_ids = {id(s) for s in prefilling_seqs}
                running_decodes = sum(
                    1
                    for s in self.running
                    if id(s) not in prefilling_ids
                    and not s.require_compress
                )
                # Keep one token of budget per running decode for the mixed
                # part of this batch, like a unified prefill/decode budget.
                budget -= min(running_decodes, max(0, budget - 1))
            if budget <= 0:
                break

            need_compress = False
            if seq.kv_len >= page_capacity:
                # All max pages are full: compress before prefilling next chunk.
                if not self.block_manager.may_compress(
                    seq, reserve_blocks=decode_reserve
                ):
                    if is_new and self._is_active_waiting(seq):
                        active_count += 1
                    skipped_ids.add(seq.request_id)
                    continue
                need_compress = True
                available_slots = page_capacity - (max_pages - 1) * self.block_size
            else:
                available_slots = page_capacity - seq.kv_len

            chunk_len = min(remaining, budget, available_slots)
            if chunk_len <= 0:
                break
            # Split the first prefill at a shared block-aligned prefix so
            # the state prefix cache can snapshot the state there.
            prefix_limit = int(getattr(seq, "prefix_cache_len", 0) or 0)
            if prefix_limit > seq.prefill_pos:
                chunk_len = min(chunk_len, prefix_limit - seq.prefill_pos)
                if chunk_len <= 0:
                    break

            if not need_compress:
                allocatable = (
                    len(seq.block_table)
                    + len(self.block_manager.free_block_ids)
                    - decode_reserve
                ) * self.block_size - seq.kv_len
                chunk_len = min(chunk_len, allocatable)
                if chunk_len <= 0:
                    if is_new and self._is_active_waiting(seq):
                        active_count += 1
                    skipped_ids.add(seq.request_id)
                    continue
                if not self.block_manager.ensure_prefill_blocks(
                    seq, seq.kv_len + chunk_len
                ):
                    break

            seq.prefill_chunk_len = chunk_len
            is_final = seq.prefill_pos + chunk_len >= total_len
            seq.status = SequenceStatus.RUNNING
            if is_final:
                del self.waiting[seq_index]
                self.running.append(seq)
            else:
                # Round-robin chunked prefill across waiting requests so one
                # long prompt does not monopolize all prefill steps.
                del self.waiting[seq_index]
                self.waiting.append(seq)
            scheduled_ids.add(seq.request_id)
            num_batched_tokens += chunk_len
            prefilling_seqs.append(seq)
            if is_new:
                active_count += 1
        if prefilling_seqs:
            if self.enable_mixed_chunk and self.running:
                self._append_mixed_decode_seqs(
                    prefilling_seqs, num_batched_tokens
                )
            self._last_was_prefill = True
            return prefilling_seqs, True
        self._last_was_prefill = False

        # decode
        running_seqs = []
        decoding_and_compressing_seqs = []
        while self.running and len(decoding_and_compressing_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            rejoining_seqs = []
            while not self.block_manager.can_append_or_compress(seq):
                victim_idx = self._select_preemption_victim(seq)
                if victim_idx is not None:
                    victim = self.running[victim_idx]
                    del self.running[victim_idx]
                    self.preempt(victim)
                elif any(s.require_compress for s in self.running):
                    for idx in range(len(self.running) - 1, -1, -1):
                        if self.running[idx].require_compress:
                            rejoining_seqs.append(self.running[idx])
                            del self.running[idx]
                            break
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
                    target = seq.kv_len + self.speculative_tokens + 1
                    limit_slots = (
                        self.block_manager.max_pages_for(seq)
                        * self.block_size
                    )
                    if target <= limit_slots:
                        self.block_manager.ensure_prefill_blocks(seq, target)
                running_seqs.append(seq)
                decoding_and_compressing_seqs.append(seq)
            self.running.extend(reversed(rejoining_seqs))
        self.running.extendleft(reversed(running_seqs))
        return decoding_and_compressing_seqs, False

    def _append_mixed_decode_seqs(
        self, prefilling_seqs: list[Sequence], num_batched_tokens: int
    ) -> None:
        remaining = self.max_num_batched_tokens - num_batched_tokens
        slots = self.max_num_seqs - len(prefilling_seqs)
        limit = min(max(0, remaining), max(0, slots))
        if limit <= 0:
            return
        prefilling_ids = {id(s) for s in prefilling_seqs}
        added = 0
        for seq in list(self.running):
            if added >= limit:
                break
            if id(seq) in prefilling_ids or seq.require_compress:
                continue
            if not self.block_manager.can_append_or_compress(seq):
                continue
            if seq.require_compress:
                continue
            self.block_manager.may_append(seq)
            seq.prefill_chunk_len = 1
            seq._mixed_decode = True
            # A mixed decode runs through the prefill path as a 1-token query
            # at the last sampled token.
            seq.prefill_pos = len(seq) - 1
            prefilling_seqs.append(seq)
            added += 1
        self.last_mixed_decode_count = added

    def preempt(self, seq: Sequence):
        assert seq.require_compress == False
        self.preempt_count += 1
        seq.preemptions = int(getattr(seq, "preemptions", 0) or 0) + 1
        seq.status = SequenceStatus.WAITING
        # Preemption restarts from the full token sequence; clear compressed
        # state so the re-prefill treats it as a fresh sequence.
        seq.compressed = False
        seq.compress_pages = 0
        seq.new_block_table = []
        seq.block_to_release = []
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
            events.append((seq, token_id))
            if seq.is_finished:
                break
        return events
