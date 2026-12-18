from collections import deque

from zipage.config import Config, score_cache_extra_blocks
from zipage.engine.sequence import Sequence, SequenceStatus
from zipage.engine.block_manager import BlockManager
from zipage.engine.scheduling_policy import SchedulingPolicy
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
        num_score_blocks = getattr(config, "num_score_blocks", None)
        if num_score_blocks is None:
            num_score_blocks = (
                int(config.num_kvcache_blocks)
                + score_cache_extra_blocks(config)
            )
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            config.max_cache_blocks_per_seq + 1,
            config.enable_prefix_cache
            and not getattr(config, "is_hybrid", False),
            dynamic_ratio=config.dynamic_cache_ratio,
            min_cache_pages=config.min_cache_pages,
            num_score_blocks=num_score_blocks,
            max_cache_pages=getattr(config, "max_cache_pages", 0),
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
        self.preempted_request_ids: list[int] = []
        self.enable_mixed_chunk = bool(
            getattr(config, "enable_mixed_chunk", False)
        )
        self.last_mixed_decode_count = 0
        self.policy = SchedulingPolicy(self)
        # Set by LLMEngine: restores a cached prefix state only after this
        # request has passed scheduler admission and is selected for prefill.
        self.prefix_restore_hook = None

    def is_finished(self):
        return not self.waiting and not self.running

    def reset(self):
        """Drop queued/running work and return the block pool to its initial state."""
        self.waiting.clear()
        self.running.clear()
        self._last_was_prefill = False
        self.block_manager.reset()
        self.preempt_count = 0
        self.preempted_request_ids.clear()

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    @staticmethod
    def _is_active_waiting(seq: Sequence) -> bool:
        return SchedulingPolicy.is_active_waiting(seq)

    def _pick_waiting_for_prefill(self, scheduled_ids: set, active_count: int):
        return self.policy.pick_waiting_for_prefill(scheduled_ids, active_count)

    def _decode_page_reserve(self) -> int:
        return self.policy.decode_page_reserve()

    def _select_preemption_victim(self, current):
        return self.policy.select_preemption_victim(current)

    def _preempt_for_priority_waiting(self, active_count: int) -> int:
        return self.policy.preempt_for_priority_waiting(active_count)

    def _reclaim_partial_prefill(self) -> bool:
        idx = self.policy.select_waiting_partial_victim()
        if idx is None:
            return False
        seq = self.waiting[idx]
        del self.waiting[idx]
        self.preempt(seq)
        return True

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
            # Restore cached prefix state only after scheduler admission chose
            # this request.  Restoring while merely enqueuing bypassed the
            # max_num_seqs/active-count limit and could pin many KV pages for
            # waiting requests.
            if (
                not seq.block_table
                and seq.kv_len == 0
                and seq.prefill_pos == 0
                and not getattr(seq, "_prefix_restore_attempted", False)
                and getattr(self, "prefix_restore_hook", None) is not None
            ):
                seq._prefix_restore_attempted = True
                self.prefix_restore_hook(seq)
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
        preempted_current = False
        while self.running and len(decoding_and_compressing_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            rejoining_seqs = []
            while not self.block_manager.can_append_or_compress(seq):
                victim_idx = self._select_preemption_victim(seq)
                if victim_idx is not None:
                    source, victim_idx = victim_idx
                    queue = (
                        self.running if source == "running" else self.waiting
                    )
                    victim = queue[victim_idx]
                    del queue[victim_idx]
                    self.preempt(victim)
                elif any(s.require_compress for s in self.running):
                    for idx in range(len(self.running) - 1, -1, -1):
                        if self.running[idx].require_compress:
                            rejoining_seqs.append(self.running[idx])
                            del self.running[idx]
                            break
                elif any(s.require_compress for s in self.waiting):
                    # A pending compression owns pages needed by this decode.
                    running_seqs.append(seq)
                    break
                else:
                    # No priority-eligible victim exists.  Reclaim the current
                    # request's own pages rather than spinning forever; it is
                    # requeued and can prefill again once memory is free.
                    self.preempt(seq)
                    preempted_current = True
                    break
            else:
                self.block_manager.may_append(seq)
                if self.speculative_tokens >= 2:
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
        if (
            not decoding_and_compressing_seqs
            and not preempted_current
            and not self.is_finished()
            and not any(s.require_compress for s in self.running)
            and not any(s.require_compress for s in self.waiting)
        ):
            # Last-resort progress guarantee when every page is held by
            # partial prefills and no decode could run.
            self._reclaim_partial_prefill()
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
        prefill_done = int(
            getattr(seq, "_turn_prefill_tokens", 0) or 0
        )
        counted = int(
            getattr(seq, "_recompute_counted_prefill", 0) or 0
        )
        if prefill_done > counted:
            seq._recompute_tokens = int(
                getattr(seq, "_recompute_tokens", 0) or 0
            ) + (prefill_done - counted)
            seq._recompute_counted_prefill = prefill_done
        seq.preemptions = int(getattr(seq, "preemptions", 0) or 0) + 1
        seq.status = SequenceStatus.WAITING
        # Preemption restarts from the full token sequence; clear compressed
        # state so the re-prefill treats it as a fresh sequence.
        seq.compressed = False
        seq.compress_pages = 0
        seq.new_block_table = []
        seq.block_to_release = []
        seq.history_pages = 0
        self.block_manager.deallocate(seq)
        self.preempted_request_ids.append(seq.request_id)
        seq._prefix_restore_attempted = False
        self.waiting.appendleft(seq)

    def release(self, seq: Sequence):
        if seq.require_compress:
            self.block_manager.deallocate_block_to_release(seq)
            if seq.new_block_table:
                seq.block_table = seq.new_block_table
                seq.new_block_table = []
            self.block_manager.commit_compression_score_table(seq)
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
                self.block_manager.commit_compression_score_table(seq)
                # Compression keeps block_size * (max_blocks_per_seq - 1)
                # tokens in the first blocks, leaving the last page active.
                seq.kv_len = (len(seq.block_table) - 1) * self.block_size
                seq.num_cached_tokens = seq.kv_len
                seq.block_hashes = [-1] * len(seq.block_table)
                seq.committed_blocks = 0
                seq.compressed = True
                seq.require_compress = False
            self.block_manager.commit_prefix_hashes(seq)
            if token_ids is not None:
                token_id = token_ids.pop(0)
                if token_id is not None:
                    seq.append_token(token_id)
                    hit_eos = not seq.ignore_eos and token_id == self.eos
                    hit_stop = token_id in getattr(seq, "stop_token_ids", ())
                    hit_len = seq.num_completion_tokens >= seq.max_tokens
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
            self.block_manager.commit_prefix_hashes(seq)
            hit_eos = not seq.ignore_eos and token_id == self.eos
            hit_stop = token_id in getattr(seq, "stop_token_ids", ())
            hit_len = seq.num_completion_tokens >= seq.max_tokens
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
