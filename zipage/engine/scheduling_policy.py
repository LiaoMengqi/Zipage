"""Pure scheduling decisions extracted from the Scheduler state machine."""


class SchedulingPolicy:
    def __init__(self, scheduler):
        self.scheduler = scheduler

    @staticmethod
    def is_active_waiting(seq) -> bool:
        return bool(seq.block_table or seq.prefill_pos > 0 or seq.kv_len > 0)

    @staticmethod
    def priority(seq) -> int:
        return int(getattr(seq, "priority", 0) or 0)

    def cache_affinity(self, seq) -> int:
        return max(
            int(getattr(seq, "num_cached_tokens", 0) or 0),
            int(getattr(seq, "prefix_cache_len", 0) or 0),
        )

    def pick_waiting_for_prefill(
        self, scheduled_ids: set, active_count: int
    ):
        """Pick a waiting request; active partial prefills are never windowed out."""
        scheduler = self.scheduler
        best_idx = None
        best_is_new = True
        best_score = None
        # Already-active partial prefills can have been rotated behind new
        # requests.  Scan the whole waiting queue for them so a bounded
        # cache-aware window can never starve an in-progress prefill.
        for idx, candidate in enumerate(scheduler.waiting):
            if (
                candidate.request_id in scheduled_ids
                or candidate.require_compress
                or not self.is_active_waiting(candidate)
            ):
                continue
            score = (
                self.priority(candidate),
                1,
                self.cache_affinity(candidate),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx
                best_is_new = False
        if active_count < scheduler.max_num_seqs:
            # Determine the highest admissible priority across the whole
            # waiting queue first.  A priority-preempted victim is pushed to
            # the front of waiting; restricting the search to a small window
            # would otherwise immediately re-dispatch that victim instead of
            # the higher-priority request that triggered preemption.
            eligible = []
            for idx, candidate in enumerate(scheduler.waiting):
                if (
                    candidate.request_id in scheduled_ids
                    or candidate.require_compress
                    or self.is_active_waiting(candidate)
                ):
                    continue
                eligible.append((idx, candidate))
            if eligible:
                top_priority = max(
                    self.priority(candidate) for _, candidate in eligible
                )
                same_priority = [
                    (idx, candidate)
                    for idx, candidate in eligible
                    if self.priority(candidate) == top_priority
                ]
                scan_limit = (
                    scheduler.cache_aware_window
                    if scheduler.cache_aware_waiting
                    else 1
                )
                for idx, candidate in same_priority[:scan_limit]:
                    score = (
                        top_priority,
                        0,
                        self.cache_affinity(candidate),
                    )
                    if best_score is None or score > best_score:
                        best_score = score
                        best_idx = idx
                        best_is_new = True
        if best_idx is None:
            return None
        return best_idx, best_is_new

    def decode_page_reserve(self) -> int:
        scheduler = self.scheduler
        reserve = 0
        horizon = max(1, int(getattr(scheduler, "speculative_tokens", 0) or 0) + 1)
        for seq in scheduler.running:
            if seq.require_compress:
                continue
            available_slots = (
                len(seq.block_table) * scheduler.block_size - seq.kv_len
            )
            if (
                available_slots < horizon
                and len(seq.block_table)
                < scheduler.block_manager.max_pages_for(seq)
            ):
                reserve += 1
        return reserve

    def select_preemption_victim(self, current):
        """Pick the lowest-priority preemptible running or partial prefill."""
        scheduler = self.scheduler
        current_priority = self.priority(current)
        best = None
        best_key = None
        order = 0
        candidates = [
            ("running", idx, seq) for idx, seq in enumerate(scheduler.running)
        ]
        # Waiting partial prefills own physical pages too.  They must be
        # valid preemption candidates or a decode page request can deadlock
        # when every free page is held by an unfinished prefill.
        candidates += [
            ("waiting", idx, seq)
            for idx, seq in enumerate(scheduler.waiting)
            if seq.block_table
        ]
        for source, idx, candidate in candidates:
            if candidate.require_compress:
                continue
            priority = self.priority(candidate)
            if priority > current_priority + scheduler.priority_preemption_threshold:
                continue
            if (
                scheduler.max_preemptions_per_request
                and int(getattr(candidate, "preemptions", 0) or 0)
                >= scheduler.max_preemptions_per_request
            ):
                continue
            key = (priority, -order)
            if best_key is None or key < best_key:
                best_key = key
                best = (source, idx)
            order += 1
        return best

    def select_waiting_partial_victim(self):
        """Lowest-priority waiting request that owns pages (deadlock fallback)."""
        scheduler = self.scheduler
        best = None
        best_key = None
        for idx, seq in enumerate(scheduler.waiting):
            if not seq.block_table or seq.require_compress:
                continue
            key = (self.priority(seq), -idx)
            if best_key is None or key < best_key:
                best_key = key
                best = idx
        return best

    def preempt_for_priority_waiting(self, active_count: int) -> int:
        """Admit higher-priority waiting work by evicting lower-priority running."""
        scheduler = self.scheduler
        while active_count >= scheduler.max_num_seqs:
            candidate = None
            for seq in scheduler.waiting:
                if self.is_active_waiting(seq) or seq.require_compress:
                    continue
                if candidate is None or self.priority(seq) > self.priority(candidate):
                    candidate = seq
            if candidate is None:
                break
            candidate_priority = self.priority(candidate)
            victim_idx = None
            victim_key = None
            for idx, seq in enumerate(scheduler.running):
                if seq.require_compress:
                    continue
                priority = self.priority(seq)
                if (
                    priority + scheduler.priority_preemption_threshold
                    >= candidate_priority
                ):
                    continue
                if (
                    scheduler.max_preemptions_per_request
                    and int(getattr(seq, "preemptions", 0) or 0)
                    >= scheduler.max_preemptions_per_request
                ):
                    continue
                key = (priority, -idx)
                if victim_key is None or key < victim_key:
                    victim_key = key
                    victim_idx = idx
            if victim_idx is None:
                break
            victim = scheduler.running[victim_idx]
            del scheduler.running[victim_idx]
            scheduler.preempt(victim)
            active_count -= 1
        return active_count
