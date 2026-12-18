"""Block-hash-addressed prefix state snapshots (KV/scores/GDN/MTP)."""


class PrefixStateCoordinator:
    def __init__(
        self,
        model_runner,
        block_manager,
        block_prefix_index,
        record_event=None,
    ):
        self.model_runner = model_runner
        self.block_manager = block_manager
        self.block_prefix_index = block_prefix_index
        self.record_event = record_event

    def _record(self, name: str) -> None:
        if self.record_event is not None:
            self.record_event(name)

    def _snapshot_budget(self, seq):
        max_pages_for = getattr(self.block_manager, "max_pages_for", None)
        if max_pages_for is None:
            return None
        try:
            return int(max_pages_for(seq))
        except Exception:
            return None

    def enabled(self) -> bool:
        config = getattr(self.model_runner, "config", None)
        if config is None or not getattr(config, "enable_prefix_cache", False):
            return False
        if getattr(config, "is_hybrid", False):
            return True
        return bool(getattr(config, "enable_compressed_prefix_cache", False))

    def assign_boundary(self, seq) -> None:
        """Pick an automatic block-aligned state-snapshot boundary."""
        if not self.enabled():
            return
        chain: list[int] = []
        cached = None
        try:
            chain = self.block_prefix_index.chain_hashes(seq.token_ids)
            common = self.block_prefix_index.common_prefix_tokens_from_hashes(
                chain
            )
        except Exception:
            common = 0
        try:
            lookup = getattr(self.model_runner, "lookup_state_prefix", None)
            cached = (
                lookup(chain, self._snapshot_budget(seq))
                if lookup is not None
                else None
            )
            if cached is not None:
                common = max(common, int(cached.get("prefix_len", 0) or 0))
        except Exception:
            pass
        try:
            self.block_prefix_index.add_hashes(chain)
        except Exception:
            pass
        block_size = self.block_prefix_index.block_size
        common = min(
            common,
            max(0, (len(seq.token_ids) - 1) // block_size) * block_size,
        )
        if common < block_size or common >= len(seq.token_ids):
            return
        config = getattr(self.model_runner, "config", None)
        if not getattr(config, "is_hybrid", False) and cached is None:
            # Full-attention snapshots are only useful once compression happened.
            try:
                page_capacity = (
                    self.block_manager.max_pages_for(seq) * block_size
                )
            except Exception:
                page_capacity = 0
            if common <= page_capacity:
                return
        seq.prefix_cache_len = int(common)
        n_blocks = common // block_size
        seq._prefix_block_hashes = chain[:n_blocks]
        seq._prefix_cache_key = chain[n_blocks - 1]
        seq._prefix_cache_pending = True

    def try_restore(self, seq) -> bool:
        """Attach a cached state snapshot (KV/scores and optional GDN/MTP)."""
        if not self.enabled():
            return False
        prefix_len = int(getattr(seq, "prefix_cache_len", 0) or 0)
        if prefix_len <= 0 or prefix_len > len(seq.token_ids):
            return False
        hashes = getattr(seq, "_prefix_block_hashes", None)
        if hashes is None:
            hashes = self.block_prefix_index.chain_hashes(seq.token_ids)
        n_blocks = prefix_len // self.block_prefix_index.block_size
        if n_blocks <= 0:
            return False
        entry = self.model_runner.lookup_state_prefix(
            list(hashes[:n_blocks]), self._snapshot_budget(seq)
        )
        if entry is None:
            self._record("prefix_cache_misses")
            return False
        previous_compressed = bool(getattr(seq, "compressed", False))
        # Set this before ensure_prefill_blocks(): compressed KV pages must not
        # be registered as ordinary token-hash blocks.
        seq.compressed = bool(entry.get("compressed", False))
        if not self.block_manager.ensure_prefill_blocks(seq, entry["kv_len"]):
            seq.compressed = previous_compressed
            self._record("prefix_cache_misses")
            return False
        if not self.model_runner.restore_state_prefix(seq, entry):
            self.block_manager.deallocate(seq)
            seq.compressed = previous_compressed
            self._record("prefix_cache_misses")
            return False
        seq.prefill_pos = int(entry["prefix_len"])
        seq.kv_len = int(entry["kv_len"])
        seq.num_cached_tokens = seq.kv_len
        seq.compressed = bool(entry["compressed"])
        # A shorter cached boundary can be extended and captured again at the
        # newly discovered common-prefix boundary.
        seq._prefix_cache_pending = bool(
            int(getattr(seq, "prefix_cache_len", 0) or 0) > seq.prefill_pos
        )
        seq._prefix_cache_hit = True
        seq.prefix_hit_tokens = (
            int(getattr(seq, "prefix_hit_tokens", 0) or 0)
            + int(entry["prefix_len"])
        )
        self._record("prefix_cache_hits")
        return True

    def maybe_capture(self, seqs) -> None:
        if not self.enabled():
            return
        for seq in seqs:
            if not getattr(seq, "_prefix_cache_pending", False):
                continue
            prefix_len = int(getattr(seq, "prefix_cache_len", 0) or 0)
            if prefix_len <= 0 or seq.prefill_pos < prefix_len:
                continue
            seq._prefix_cache_pending = False
            config = getattr(self.model_runner, "config", None)
            if not getattr(config, "is_hybrid", False) and not getattr(
                seq, "compressed", False
            ):
                continue
            key = getattr(seq, "_prefix_cache_key", None)
            if key is None:
                key = self.block_prefix_index.hash_prefix(
                    seq.token_ids, prefix_len
                )
            budget = self._snapshot_budget(seq)
            if budget is not None:
                key = (key, budget)
            if (
                seq.prefill_pos == prefix_len
                and self.model_runner.capture_state_prefix(
                    seq, prefix_len, key=key
                )
            ):
                self._record("prefix_cache_captures")

    def reset(self) -> None:
        self.block_prefix_index.clear()
